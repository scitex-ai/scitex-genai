from __future__ import annotations

import asyncio
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from _waits import MUST_HAPPEN_S, until

pytest.importorskip("fastapi")

from scitex_genai.gateway._errors import InferenceAdmissionError
from scitex_genai.gateway._health import UpstreamReachability
from scitex_genai.gateway._inference import (
    InferenceBackend,
    InferenceMemberResumeError,
    InferenceUpstreamPool,
    _ClientDisconnected,
    request_session_key,
)
from scitex_genai.gateway._server import create_app
from scitex_genai.gateway._sglang_metrics import SGLangSchedulerObservation


async def _raised_async(awaitable) -> BaseException | None:
    try:
        await awaitable
    except BaseException as exc:
        return exc
    return None


def _heterogeneous_pool(*, capacity: int = 1) -> InferenceUpstreamPool:
    return InferenceUpstreamPool.from_specs(
        (
            SimpleNamespace(label="qwen-tp1", url="http://tp1:1", token_capacity=100),
            SimpleNamespace(label="qwen-tp2", url="http://tp2:2", token_capacity=1_000),
        ),
        capacity_per_upstream=capacity,
        max_queue_size=8,
    )


@pytest.mark.asyncio
async def test_pre_cutoff_waiter_finishes_before_member_quiesce_barrier() -> None:
    # Arrange
    pool = InferenceUpstreamPool.from_urls(
        "http://only:1", capacity_per_upstream=1, max_queue_size=4
    )
    first = await pool.acquire("first")
    waiter = asyncio.create_task(pool.acquire("waiter"))
    await until(lambda: pool.upstreams[0].queued == 1)

    # Act
    barrier = asyncio.create_task(
        pool.begin_member_quiesce("http://only:1", MUST_HAPPEN_S)
    )
    await until(lambda: pool.upstreams[0].quiesced)
    await pool.release(first, session_id="first")
    admitted = await asyncio.wait_for(waiter, MUST_HAPPEN_S)
    barrier_waiting = not barrier.done()
    await pool.release(admitted, session_id="waiter")
    state = await asyncio.wait_for(barrier, MUST_HAPPEN_S)

    # Assert
    assert (barrier_waiting, state.empty, state.held, state.quiesced) == (
        True,
        True,
        0,
        True,
    )


@pytest.mark.asyncio
async def test_post_cutoff_sticky_work_is_held_without_repin_then_resumed() -> None:
    # Arrange
    pool = _heterogeneous_pool()
    home_alias = await pool.route_alias("sticky", input_tokens=500)
    home = await pool.acquire("sticky", input_tokens=500, selected_alias="qwen-tp2")
    await pool.release(home, input_tokens=500, session_id="sticky")
    await pool.begin_member_quiesce("qwen-tp2", MUST_HAPPEN_S)

    # Act
    held = asyncio.create_task(pool.acquire("sticky", input_tokens=50))
    await until(lambda: pool.upstreams[1].held == 1)
    state = await pool.member_state("qwen-tp2")
    held_before_resume = held.done()
    pinned_alias = pool._sessions["sticky"]
    await pool._resume_member_after_validation("qwen-tp2")
    admitted = await asyncio.wait_for(held, MUST_HAPPEN_S)
    await pool.release(admitted, input_tokens=50, session_id="sticky")

    # Assert
    assert (
        home_alias,
        held_before_resume,
        state.empty,
        state.held,
        pinned_alias,
        admitted.alias,
    ) == (
        "qwen-tp2",
        False,
        True,
        1,
        "qwen-tp2",
        "qwen-tp2",
    )


@pytest.mark.asyncio
async def test_only_capable_request_is_held_for_quiesced_tp2() -> None:
    # Arrange
    pool = _heterogeneous_pool()
    await pool.begin_member_quiesce("qwen-tp2", MUST_HAPPEN_S)

    # Act
    large = asyncio.create_task(pool.acquire("large", input_tokens=500))
    await until(lambda: pool.upstreams[1].held == 1)
    was_held = not large.done()
    pinned_alias = pool._sessions["large"]
    large.cancel()
    cancelled = await _raised_async(large)

    # Assert
    assert (was_held, pinned_alias, type(cancelled)) == (
        True,
        "qwen-tp2",
        asyncio.CancelledError,
    )


@pytest.mark.asyncio
async def test_unpinned_capable_request_routes_around_quiesced_member() -> None:
    # Arrange
    pool = _heterogeneous_pool()
    await pool.begin_member_quiesce("qwen-tp2", MUST_HAPPEN_S)

    # Act
    selected = await asyncio.wait_for(
        pool.acquire("small", input_tokens=50), MUST_HAPPEN_S
    )
    await pool.release(selected, input_tokens=50, session_id="small")

    # Assert
    assert selected.alias == "qwen-tp1"


@pytest.mark.asyncio
async def test_tp1_queue_progress_is_unaffected_by_tp2_quiesce() -> None:
    # Arrange
    pool = _heterogeneous_pool()
    first = await pool.acquire("tp1-first", input_tokens=50, selected_alias="qwen-tp1")
    waiter = asyncio.create_task(
        pool.acquire("tp1-waiter", input_tokens=50, selected_alias="qwen-tp1")
    )
    await until(lambda: pool.upstreams[0].queued == 1)

    # Act
    await pool.begin_member_quiesce("qwen-tp2", MUST_HAPPEN_S)
    await pool.release(first, input_tokens=50, session_id="tp1-first")
    admitted = await asyncio.wait_for(waiter, MUST_HAPPEN_S)
    await pool.release(admitted, input_tokens=50, session_id="tp1-waiter")

    # Assert
    assert admitted.alias == "qwen-tp1"


@pytest.mark.asyncio
async def test_cutoff_is_atomic_and_barrier_ignores_later_held_work() -> None:
    # Arrange
    pool = InferenceUpstreamPool.from_urls("http://only:1")
    owned = await pool.acquire("before")

    # Act
    barrier = asyncio.create_task(
        pool.begin_member_quiesce("http://only:1", MUST_HAPPEN_S)
    )
    await until(lambda: pool.upstreams[0].quiesced)
    later = asyncio.create_task(pool.acquire("after"))
    await until(lambda: pool.upstreams[0].held == 1)
    await pool.release(owned, session_id="before")

    state = await asyncio.wait_for(barrier, MUST_HAPPEN_S)
    later_was_held = not later.done()
    later.cancel()
    cancelled = await _raised_async(later)

    # Assert
    assert (
        state.in_flight,
        state.queued,
        state.held,
        later_was_held,
        type(cancelled),
    ) == (0, 0, 1, True, asyncio.CancelledError)


@pytest.mark.asyncio
async def test_quiesce_timeout_preserves_fence_and_owned_work() -> None:
    # Arrange
    async def scheduler_probe(url: str, timeout_s: float):
        return SGLangSchedulerObservation("1" * 32, 0, 0, 0.0)

    pool = InferenceUpstreamPool.from_specs(
        (SimpleNamespace(label="only", url="http://only:1", token_capacity=1_000),)
    )
    owned = await pool.acquire("owned")
    backend = InferenceBackend(pool, scheduler_probe=scheduler_probe)
    app = create_app(backend, api_key="secret")
    transport = httpx.ASGITransport(app=app)

    # Act
    async with httpx.AsyncClient(
        transport=transport, base_url="http://gateway"
    ) as client:
        response = await client.post(
            "/admin/members/only/quiesce?timeout_s=0.001",
            headers={"x-api-key": "secret"},
        )
    state = await pool.member_state("only")
    await pool.release(owned, session_id="owned")

    # Assert
    assert (response.status_code, response.json()["in_flight"], state.quiesced) == (
        409,
        1,
        True,
    )


@pytest.mark.asyncio
async def test_disconnected_held_ticket_cleans_all_counters() -> None:
    # Arrange
    pool = InferenceUpstreamPool.from_urls("http://only:1")
    await pool.begin_member_quiesce("http://only:1", MUST_HAPPEN_S)
    backend = InferenceBackend(pool)
    disconnected = asyncio.Event()

    async def client_disconnected() -> bool:
        return disconnected.is_set()

    # Act
    held = asyncio.create_task(
        backend._acquire_while_connected(
            "gone",
            exclude=set(),
            input_tokens=7,
            priority=False,
            cold_prefill=False,
            admission_class="unclassified",
            cache_classification="unknown",
            predicted_uncached_tokens=7,
            selected_alias="http://only:1",
            client_disconnected=client_disconnected,
        )
    )
    await until(lambda: pool.upstreams[0].held == 1)
    disconnected.set()
    error = await _raised_async(held)
    snapshot = await pool.observability_snapshot()

    # Assert
    assert (
        type(error),
        pool.upstreams[0].held,
        pool.upstreams[0].input_tokens_held,
        snapshot["held"],
        snapshot["input_tokens_held"],
    ) == (_ClientDisconnected, 0, 0, 0, 0)


@pytest.mark.asyncio
async def test_global_drain_still_wakes_held_work_and_reaches_zero() -> None:
    # Arrange
    pool = InferenceUpstreamPool.from_urls("http://only:1")
    await pool.begin_member_quiesce("http://only:1", MUST_HAPPEN_S)
    held = asyncio.create_task(pool.acquire("held"))
    await until(lambda: pool.upstreams[0].held == 1)

    # Act
    drained = await asyncio.wait_for(pool.begin_drain(MUST_HAPPEN_S), MUST_HAPPEN_S)
    error = await _raised_async(held)

    # Assert
    assert (drained.empty, type(error), pool.upstreams[0].held) == (
        True,
        InferenceAdmissionError,
        0,
    )


@pytest.mark.asyncio
async def test_admin_member_quiesce_requires_auth_and_valid_alias() -> None:
    # Arrange
    pool = InferenceUpstreamPool.from_specs(
        (SimpleNamespace(label="only", url="http://only:1", token_capacity=1_000),)
    )
    backend = InferenceBackend(pool)
    app = create_app(backend, api_key="secret")
    transport = httpx.ASGITransport(app=app)

    # Act
    async with httpx.AsyncClient(
        transport=transport, base_url="http://gateway"
    ) as client:
        denied = await client.post("/admin/members/only/quiesce")
        missing = await client.post(
            "/admin/members/missing/quiesce", headers={"x-api-key": "secret"}
        )

    # Assert
    assert (
        denied.status_code,
        missing.status_code,
        missing.json()["error"]["type"],
    ) == (
        401,
        404,
        "member_not_found",
    )


@pytest.mark.asyncio
async def test_resume_requires_health_and_new_authoritative_generation() -> None:
    # Arrange
    generations = iter(("1" * 32, "1" * 32, "2" * 32))
    health = iter((False, True, True))

    async def scheduler_probe(url: str, timeout_s: float):
        return SGLangSchedulerObservation(next(generations), 0, 0, 0.0)

    async def health_probe(url: str, timeout_s: float):
        reachable = next(health)
        return UpstreamReachability(
            reachable,
            "responded" if reachable else "connection_refused",
            0.1,
            "now",
            http_status=200 if reachable else None,
        )

    pool = InferenceUpstreamPool.from_specs(
        (SimpleNamespace(label="qwen-tp2", url="http://tp2:2", token_capacity=1_000),)
    )
    backend = InferenceBackend(
        pool,
        scheduler_probe=scheduler_probe,
        health_probe=health_probe,
        health_cache_ttl_s=0,
    )
    old_generation = backend.observe_engine_generation(
        upstream="qwen-tp2", engine_generation="1" * 32
    )
    body = b'{"messages":[{"role":"user","content":"hello"}]}'
    prior = backend.admission_predictions.predict(
        session_id="sticky",
        upstream="qwen-tp2",
        engine_generation=old_generation,
        body=body,
        estimated_input_tokens=10,
    )
    backend.admission_predictions.observe(
        prior,
        session_id="sticky",
        upstream="qwen-tp2",
        reported_input_tokens=10,
        cached_tokens=10,
        cache_tier="device",
    )

    # Act
    await backend.quiesce_member("qwen-tp2", MUST_HAPPEN_S)
    during_cutover = backend.admission_predictions.predict(
        session_id="sticky",
        upstream="qwen-tp2",
        engine_generation=backend._engine_generations["qwen-tp2"],
        body=body,
        estimated_input_tokens=10,
    )
    held = asyncio.create_task(pool.acquire("sticky", input_tokens=10))
    await until(lambda: pool.upstreams[0].held == 1)

    health_error = await _raised_async(backend.resume_member("qwen-tp2"))
    generation_error = await _raised_async(backend.resume_member("qwen-tp2"))
    held_before_valid_resume = not held.done()
    remained_quiesced = pool.upstreams[0].quiesced
    await backend.resume_member("qwen-tp2")
    admitted = await asyncio.wait_for(held, MUST_HAPPEN_S)
    after_cutover = backend.admission_predictions.predict(
        session_id="sticky",
        upstream="qwen-tp2",
        engine_generation=backend._engine_generations["qwen-tp2"],
        body=body,
        estimated_input_tokens=10,
    )
    await pool.release(admitted, input_tokens=10, session_id="sticky")

    # Assert
    assert (
        type(health_error),
        "fresh health validation" in str(health_error),
        type(generation_error),
        "pre-quiesce engine generation" in str(generation_error),
        held_before_valid_resume,
        remained_quiesced,
        during_cutover.evidence,
        after_cutover.evidence,
        after_cutover.engine_generation != old_generation,
    ) == (
        InferenceMemberResumeError,
        True,
        InferenceMemberResumeError,
        True,
        True,
        True,
        "no-compatible-history",
        "no-compatible-history",
        True,
    )


@asynccontextmanager
async def _gateway(*urls, capacity=4, sole_hold_s=0.5):
    """A gateway whose questions wait only briefly for a member in maintenance."""
    pool = InferenceUpstreamPool.from_urls(list(urls), capacity_per_upstream=capacity)
    pool.member_hold_s = 0.2
    pool.sole_member_hold_s = sole_hold_s
    backend = InferenceBackend(pool, health_probe_timeout_s=MUST_HAPPEN_S)
    app = create_app(backend, api_key="secret")
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway"
        ) as client,
    ):

        async def ask(session: str) -> httpx.Response:
            question = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "q"}]},
                headers={"x-api-key": "secret", "x-scitex-session-id": session},
            )
            return await asyncio.wait_for(question, 10)

        yield backend, ask


def _is_retryable(answer: httpx.Response) -> bool:
    return (
        answer.status_code == 503
        and answer.json()["error"]["type"] == "upstream_maintenance"
        and int(answer.headers.get("retry-after", 0)) > 0
    )


@pytest.mark.asyncio
async def test_a_question_for_the_only_member_is_refused_at_the_limit(
    upstream_factory,
) -> None:
    # Arrange
    only = upstream_factory()
    async with _gateway(only.url) as (backend, ask):
        pool = backend.pool
        await pool.begin_member_quiesce(only.url, MUST_HAPPEN_S)
        # Act
        answer = await ask("a")
    # Assert
    assert _is_retryable(answer)


@pytest.mark.asyncio
async def test_a_stopped_member_in_maintenance_is_refused_the_same_way(
    upstream_factory,
) -> None:
    # Arrange
    only = upstream_factory()
    async with _gateway(only.url) as (backend, ask):
        pool = backend.pool
        await pool.begin_member_quiesce(only.url, MUST_HAPPEN_S)
        only.close()
        # Act
        answer = await ask("a")
    # Assert
    assert _is_retryable(answer)


@pytest.mark.asyncio
async def test_a_conversation_leaves_its_member_in_maintenance_for_a_healthy_one(
    upstream_factory,
) -> None:
    # Arrange
    home, other = upstream_factory(), upstream_factory()
    async with _gateway(home.url, other.url, sole_hold_s=MUST_HAPPEN_S) as (backend, ask):
        pool = backend.pool
        pool._sessions[request_session_key({"x-scitex-session-id": "a"})] = home.url
        await ask("a")
        await pool.begin_member_quiesce(home.url, MUST_HAPPEN_S)
        # Act
        answer = await ask("a")
        questions = [
            sum(r["path"].startswith("/v1/chat") for r in engine.requests)
            for engine in (home, other)
        ]
    # Assert
    assert (answer.status_code, questions) == (200, [1, 1])


@pytest.mark.asyncio
@pytest.mark.parametrize("members", [1, 2])
async def test_a_queued_question_does_not_wait_for_a_member_in_maintenance(
    upstream_factory, members
) -> None:
    # Arrange
    release = threading.Event()
    busy = upstream_factory(block_until=release, block_path="/v1/chat/completions")
    urls = [busy.url, upstream_factory().url][:members]
    async with _gateway(*urls, capacity=1) as (backend, ask):
        pool = backend.pool
        for session in ("running", "waiting"):
            key = request_session_key({"x-scitex-session-id": session})
            pool._sessions[key] = busy.url
        running = asyncio.create_task(ask("running"))
        await until(lambda: pool.upstreams[0].in_flight == 1)
        waiting = asyncio.create_task(ask("waiting"))
        await until(lambda: pool.upstreams[0].queued == 1)
        barrier = asyncio.create_task(
            pool.begin_member_quiesce(busy.url, MUST_HAPPEN_S)
        )
        # Act
        try:
            answer = await waiting
        finally:
            release.set()
            finished = await running
            await barrier
    # Assert
    assert (
        answer.status_code == 200 if members == 2 else _is_retryable(answer),
        finished.status_code,
    ) == (True, 200)


@pytest.mark.asyncio
async def test_a_held_question_survives_a_change_of_the_only_engine(
    upstream_factory,
) -> None:
    # Arrange
    only = upstream_factory(engine_generation="1" * 32)
    async with _gateway(only.url, sole_hold_s=MUST_HAPPEN_S) as (backend, ask):
        member = backend.pool.upstreams[0]
        await backend.quiesce_member(only.url, MUST_HAPPEN_S)
        held = asyncio.create_task(ask("a"))
        await until(lambda: member.held == 1)
        await backend.pool.mark_unreachable(member, reason="connection_refused")
        await asyncio.sleep(0.4)  # longer than with another member
        waited = not held.done()
        # Act
        only.engine_generation = "2" * 32
        await backend.resume_member(only.url)
        answer = await held
    # Assert
    assert (waited, answer.status_code) == (True, 200)


@pytest.mark.asyncio
async def test_a_question_asked_while_the_only_engine_is_away_is_held(
    upstream_factory,
) -> None:
    # Arrange
    only = upstream_factory()
    async with _gateway(only.url, sole_hold_s=MUST_HAPPEN_S) as (backend, ask):
        member = backend.pool.upstreams[0]
        await backend.pool.begin_member_quiesce(only.url, MUST_HAPPEN_S)
        only.close()
        await backend.probe_upstreams()
        # Act
        question = asyncio.create_task(ask("a"))
        await until(lambda: member.held == 1 or question.done())
        held = (member.reachable, question.done())
        question.cancel()
        await _raised_async(question)
    # Assert
    assert held == (False, False)
