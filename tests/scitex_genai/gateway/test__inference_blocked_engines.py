"""An engine whose connection failed once comes back by itself; nobody calls /health in these tests."""

from __future__ import annotations

import asyncio
import http.server
import json
import threading
import time
from contextlib import asynccontextmanager, contextmanager

import httpx
import pytest

pytest.importorskip("fastapi")

from scitex_genai.gateway._external import (
    ExternalProviderBackend,
    ExternalProviderPolicy,
)
from scitex_genai.gateway._inference import InferenceBackend, InferenceUpstreamPool
from scitex_genai.gateway._server import create_app

KEY = {"authorization": "Bearer relay-secret"}


@contextmanager
def _engine(port=0, models_take_s=0.0, answer_takes_s=0.0, name="engine"):
    """A made-up engine; yields its port and the list of questions it got."""
    asked = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def _answer(self):
            body = json.dumps({"model": name, "usage": {}, "choices": []}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            time.sleep(models_take_s)
            self._answer()

        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            asked.append(self.path)
            time.sleep(answer_takes_s)
            self._answer()

        def log_message(self, *_args):
            pass

        def handle(self):
            try:
                super().handle()
            except ConnectionError:
                pass  # the gateway gave up waiting

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_address[1], asked
    finally:
        server.shutdown()
        server.server_close()


@asynccontextmanager
async def _serving(backend):
    app = create_app(backend, api_key="relay-secret")
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client,
    ):
        yield client


def _backend(*ports, **options):
    pool = InferenceUpstreamPool.from_urls(
        [f"http://127.0.0.1:{p}" for p in ports], token_capacity_per_upstream=None
    )
    return InferenceBackend(pool, unreachable_cooldown_s=0.2, **options)


async def _ask(client, n=0, model="m"):
    body = {"model": model, "max_tokens": 5, "messages": [{"role": "user", "content": f"question {n}"}]}
    return (await client.post("/v1/chat/completions", json=body, headers=KEY)).status_code


async def _free_port():
    with _engine() as (port, _asked):
        return port


@pytest.mark.asyncio
async def test_one_of_two_engines_gets_questions_again():
    # Arrange
    gone = await _free_port()
    with _engine() as (steady, _):
        async with _serving(_backend(gone, steady)) as client:
            for n in range(4):
                await _ask(client, n)
            with _engine(gone) as (_, asked):
                await asyncio.sleep(1.6)
                # Act
                for n in range(10, 22):
                    await _ask(client, n)
    # Assert
    assert len(asked) >= 4


@pytest.mark.asyncio
async def test_no_question_is_refused_while_one_engine_is_blocked():
    # Arrange
    gone = await _free_port()
    with _engine() as (steady, _):
        async with _serving(_backend(gone, steady)) as client:
            # Act
            answers = [await _ask(client, n) for n in range(8)]
    # Assert
    assert answers == [200] * 8


@pytest.mark.asyncio
async def test_working_engine_is_not_probed_for_the_blocked_one():
    # Arrange
    gone = await _free_port()
    probed = []

    async def probe(url, timeout_s, **_extra):
        from scitex_genai.gateway._health import timed_out_reachability

        probed.append(url)
        return timed_out_reachability(time.monotonic(), monotonic=time.monotonic)

    with _engine() as (steady, _):
        backend = _backend(gone, steady)
        backend._health_probe = probe
        async with _serving(backend) as client:
            for n in range(4):
                await _ask(client, n)
            # Act
            await asyncio.sleep(1.4)
    # Assert
    assert set(probed) == {f"http://127.0.0.1:{gone}"}


@pytest.mark.asyncio
async def test_slow_but_healthy_engine_is_let_back_in():
    # Arrange
    gone = await _free_port()
    async with _serving(_backend(gone)) as client:
        await _ask(client)
        with _engine(gone, models_take_s=1.5):
            await asyncio.sleep(3.0)
            # Act
            status = await _ask(client)
    # Assert
    assert status == 200


@pytest.mark.asyncio
async def test_outside_provider_is_tried_again_after_the_pause():
    # Arrange
    gone = await _free_port()
    policy = ExternalProviderPolicy(
        provider="vendor",
        upstream_api_key="vendor-secret",
        canonical_model="m",
        model_aliases=(),
        max_tokens_per_request=100,
        max_requests_per_run=10,
        max_input_tokens_per_run=100_000,
        max_output_tokens_per_run=1_000,
        max_total_tokens_per_run=100_000,
        input_usd_per_million_tokens=0.1,
        output_usd_per_million_tokens=0.2,
    )
    pool = InferenceUpstreamPool.from_urls([f"http://127.0.0.1:{gone}"])
    async with _serving(ExternalProviderBackend(pool, policy=policy)) as client:
        await _ask(client)
        with _engine(gone, name="m"):  # the policy checks the model the provider names
            await asyncio.sleep(1.4)
            # Act
            status = await _ask(client)
    # Assert
    assert status == 200


@pytest.mark.asyncio
async def test_engine_comes_back_with_continuation_qos():
    # Arrange
    gone = await _free_port()
    with _engine() as (steady, _):
        async with _serving(_backend(gone, steady, continuation_qos_enabled=True)) as client:
            for n in range(4):
                await _ask(client, n)
            with _engine(gone) as (_, asked):
                await asyncio.sleep(1.8)
                # Act
                for n in range(10, 22):
                    await _ask(client, n)
    # Assert
    assert len(asked) >= 4


@pytest.mark.asyncio
async def test_health_does_not_cut_off_a_busy_engine():
    # Arrange
    with _engine(models_take_s=1.5, answer_takes_s=3.0) as (port, _):
        async with _serving(_backend(port)) as client:
            question = asyncio.create_task(_ask(client))
            await asyncio.sleep(0.3)
            # Act
            await client.get("/health")
            status = await question
    # Assert
    assert status == 200


@pytest.mark.asyncio
async def test_question_sent_during_the_health_test_of_a_slow_engine_is_answered():
    # Arrange
    with _engine(models_take_s=1.5) as (port, _):
        async with _serving(_backend(port)) as client:
            health = asyncio.create_task(client.get("/health"))
            await asyncio.sleep(0.5)
            # Act
            status = await _ask(client)
            await health
    # Assert
    assert status == 200


@pytest.mark.asyncio
async def test_old_check_does_not_take_out_an_engine_that_came_back():
    # Arrange
    late = asyncio.Event()

    async def probe(_url, _timeout_s, **_extra):
        from scitex_genai.gateway._health import timed_out_reachability

        await late.wait()
        return timed_out_reachability(time.monotonic(), monotonic=time.monotonic)

    backend = _backend(await _free_port())
    backend._health_probe = probe
    member = backend.pool.upstreams[0]
    check = asyncio.create_task(backend._take_out_if_absent(member))
    await asyncio.sleep(0.05)
    await backend.pool.cool_down(member, 0.0)  # it fails and comes back meanwhile
    # Act
    late.set()
    await check
    # Assert
    assert member.reachable is not False


@pytest.mark.asyncio
async def test_health_takes_out_an_engine_that_hangs():
    # Arrange
    with _engine(models_take_s=9.0, answer_takes_s=9.0) as (port, _):
        async with _serving(_backend(port)) as client:
            question = asyncio.create_task(_ask(client))
            await asyncio.sleep(0.3)
            started = time.monotonic()
            # Act
            await client.get("/health")
            status = await question
            took = time.monotonic() - started
    # Assert
    assert (status >= 500, took < 8.0) == (True, True)


@pytest.mark.asyncio
async def test_watcher_outlives_a_probe_that_raises():
    # Arrange
    gone = await _free_port()
    calls = []

    async def probe(url, timeout_s, **_extra):
        from scitex_genai.gateway._health import probe_upstream

        calls.append(url)
        if len(calls) == 1:
            raise RuntimeError("made up")
        return await probe_upstream(url, timeout_s=timeout_s)

    with _engine() as (steady, _):
        backend = _backend(gone, steady)
        backend._health_probe = probe
        async with _serving(backend) as client:
            for n in range(4):
                await _ask(client, n)
            with _engine(gone):
                # Act
                await asyncio.sleep(3.6)
                back = next(m for m in backend.pool.upstreams if str(gone) in m.base_url).reachable
    # Assert
    assert back is True


@pytest.mark.asyncio
async def test_watchers_end_with_the_gateway():
    # Arrange
    backend = _backend(await _free_port())
    async with _serving(backend) as client:
        await _ask(client)
        # Act
        watchers = list(backend._return_watchers.values())
    # Assert
    assert [w.done() for w in watchers] == [True]


def test_a_setting_that_is_no_text_does_not_stop_the_gateway(tmp_path):
    # Arrange
    from scitex_genai.gateway._settings import load_settings

    path = tmp_path / "config.yaml"
    path.write_text("gateway:\n  port: 8771\n  on: 1\n  5: 1\n")
    # Act
    settings = load_settings(path)
    # Assert
    assert settings.port == 8771


def test_unknown_setting_is_named(tmp_path, caplog):
    # Arrange
    from scitex_genai.gateway._settings import load_settings

    path = tmp_path / "config.yaml"
    path.write_text("gateway:\n  admin-routes: false\n")
    # Act
    load_settings(path)
    # Assert
    assert "admin-routes" in caplog.text
