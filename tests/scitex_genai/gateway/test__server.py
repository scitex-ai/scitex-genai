from __future__ import annotations

import asyncio
import inspect
import json
import logging
import signal
import threading
from contextlib import asynccontextmanager, suppress
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
import uvicorn
from _waits import MUST_HAPPEN_S, until

# The gateway app is FastAPI-based (`create_app` resolves fastapi lazily);
# skip cleanly on installs without the [gateway] extra.
pytest.importorskip("fastapi")

from scitex_genai.gateway._errors import InferenceAdmissionError, RateLimitError
from scitex_genai.gateway._health import UpstreamReachability
from scitex_genai.gateway._identity import GatewayIdentity
from scitex_genai.gateway._inference import InferenceBackend, InferenceUpstreamPool
from scitex_genai.gateway._server import (
    _build_uvicorn_server,
    _codex_responses_payload,
    _supported,
    create_app,
)


def test_codex_responses_payload_expands_string_input() -> None:
    # Arrange
    body = {"model": "gpt-5.6-sol", "input": "Hello"}

    # Act
    payload = _codex_responses_payload(body)

    # Assert
    assert payload == {
        "model": "gpt-5.6-sol",
        "input": [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "Hello"}],
            }
        ],
        "stream": True,
        "store": False,
    }


class _Pool:
    accounts = [object()]


class _Backend:
    pool = _Pool()
    refreshed = 0

    async def refresh_usage(self) -> None:
        self.refreshed += 1

    async def stream(self, payload, *, session_id=""):
        yield {"type": "response.created", "response": {"id": "resp-1"}}
        yield {
            "type": "response.output_item.added",
            "item": {"type": "message", "id": "item-1"},
        }
        yield {"type": "response.output_text.delta", "delta": "Hello"}
        yield {
            "type": "response.output_item.done",
            "item": {
                "type": "message",
                "id": "item-1",
                "content": [{"type": "output_text", "text": "Hello"}],
            },
        }
        yield {
            "type": "response.completed",
            "response": {
                "id": "resp-1",
                "object": "response",
                "status": "completed",
                "model": "gpt-5.6-sol",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Hello"}],
                    }
                ],
                "usage": {"input_tokens": 3, "output_tokens": 1},
            },
        }


def _body(*, stream: bool) -> dict:
    return {
        "model": "gpt-5.4",
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": stream,
    }


@pytest.fixture
def app():
    return create_app(_Backend(), api_key="relay-secret")


@pytest_asyncio.fixture
async def client(app):
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gateway.test"
        ) as test_client:
            yield test_client


@pytest.mark.asyncio
async def test_messages_rejects_missing_api_key(client) -> None:
    # Arrange
    # Act
    response = await client.post("/v1/messages", json=_body(stream=False))
    # Assert
    assert (response.status_code, response.json()["error"]["type"]) == (
        401,
        "authentication_error",
    )


@pytest.mark.asyncio
async def test_nonstream_messages_returns_anthropic_shape(client) -> None:
    # Arrange
    # Act
    response = await client.post(
        "/v1/messages",
        json=_body(stream=False),
        headers={"x-api-key": "relay-secret", "session_id": "session-a"},
    )
    # Assert
    assert (
        response.status_code,
        response.json()["content"],
        response.json()["usage"],
    ) == (
        200,
        [{"type": "text", "text": "Hello"}],
        {"input_tokens": 3, "output_tokens": 1},
    )


@pytest.mark.asyncio
async def test_stream_messages_returns_anthropic_sse(client) -> None:
    # Arrange
    # Act
    response = await client.post(
        "/v1/messages",
        json=_body(stream=True),
        headers={"Authorization": "Bearer relay-secret"},
    )
    # Assert
    assert (
        response.status_code,
        response.headers["content-type"].startswith("text/event-stream"),
        "event: message_start" in response.text,
        "event: content_block_delta" in response.text,
        "event: message_stop" in response.text,
    ) == (200, True, True, True, True)


@pytest.mark.asyncio
async def test_responses_rejects_missing_api_key_in_openai_shape(client) -> None:
    # Arrange
    body = {"model": "gpt-5.6-sol", "input": "Hello"}
    # Act
    response = await client.post("/v1/responses", json=body)
    # Assert
    assert (response.status_code, response.json()["error"]["type"]) == (
        401,
        "authentication_error",
    )


@pytest.mark.asyncio
async def test_nonstream_responses_returns_openai_shape(client) -> None:
    # Arrange
    headers = {"Authorization": "Bearer relay-secret"}
    # Act
    response = await client.post(
        "/v1/responses",
        json={"model": "gpt-5.6-sol", "input": "Hello", "stream": False},
        headers=headers,
    )
    # Assert
    assert (
        response.status_code,
        response.json()["id"],
        response.json()["output"][0]["content"][0]["text"],
    ) == (200, "resp-1", "Hello")


@pytest.mark.asyncio
async def test_stream_responses_returns_native_sse(client) -> None:
    # Arrange
    headers = {
        "x-api-key": "relay-secret",
        "x-session-id": "sac:scitex-hub:gpt-sol",
    }
    # Act
    response = await client.post(
        "/v1/responses",
        json={"model": "gpt-5.6-sol", "input": "Hello", "stream": True},
        headers=headers,
    )
    # Assert
    assert (
        response.status_code,
        response.headers["content-type"].startswith("text/event-stream"),
        "event: response.created" in response.text,
        "event: response.output_text.delta" in response.text,
        "event: response.completed" in response.text,
    ) == (200, True, True, True, True)


def test_codex_responses_payload_normalizes_list_items() -> None:
    # Arrange: the Responses shorthand Codex clients actually send — message
    # items with shorthand (string) content, plus an already-typed part and a
    # non-message item that must travel untouched.
    body = {
        "model": "gpt-5.6-sol",
        "input": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": [{"type": "input_text", "text": "kept"}]},
            {"type": "function_call_output", "call_id": "call-1", "output": "{}"},
        ],
        "stream": False,
    }

    # Act
    payload = _codex_responses_payload(body)

    # Assert
    assert (
        payload["input"][0],
        payload["input"][1],
        payload["input"][2],
        payload["input"][3],
        payload["stream"],
        payload["store"],
    ) == (
        {"role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
        {"role": "assistant", "content": [{"type": "output_text", "text": "Hello"}]},
        {"role": "user", "content": [{"type": "input_text", "text": "kept"}]},
        {"type": "function_call_output", "call_id": "call-1", "output": "{}"},
        True,
        False,
    )


class _RecordingBackend(_Backend):
    """A Codex backend that records the payload and session the route built."""

    def __init__(self) -> None:
        self.requests: list[dict] = []

    async def stream(self, payload, *, session_id=""):
        self.requests.append({"payload": payload, "session_id": session_id})
        async for event in super().stream(payload, session_id=session_id):
            yield event


class _FailingBackend(_Backend):
    """A Codex backend whose transport refuses before it yields an event."""

    def __init__(self, error: Exception) -> None:
        self.error = error

    async def stream(self, payload, *, session_id=""):
        raise self.error
        yield {}  # pragma: no cover - keeps this an async generator


class _FailureEventBackend(_Backend):
    """A Codex backend whose turn ends in an upstream failure event."""

    def __init__(self, event: dict) -> None:
        self.event = event

    async def stream(self, payload, *, session_id=""):
        yield {"type": "response.created", "response": {"id": "resp-1"}}
        yield self.event


@asynccontextmanager
async def _serving_codex(backend):
    """Serve an arbitrary Codex-style backend through the real gateway app."""
    app = create_app(backend, api_key="relay-secret")
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gateway.test"
        ) as test_client:
            yield test_client


def _sse_error_payload(text: str) -> dict:
    """The JSON of the last ``data:`` frame in an OpenAI-protocol SSE body."""
    frame = [line for line in text.splitlines() if line.startswith("data: ")][-1]
    return json.loads(frame.removeprefix("data: "))


@pytest.mark.asyncio
async def test_responses_requires_a_model_and_an_input(client) -> None:
    # Arrange
    headers = {"Authorization": "Bearer relay-secret"}
    # Act
    missing_model = await client.post(
        "/v1/responses", json={"input": "Hello"}, headers=headers
    )
    missing_input = await client.post(
        "/v1/responses", json={"model": "gpt-5.6-sol"}, headers=headers
    )
    # Assert
    assert (
        missing_model.status_code,
        missing_input.status_code,
        missing_model.json()["error"]["type"],
        missing_input.json()["error"]["type"],
        "model" in missing_model.json()["error"]["message"],
        "input" in missing_input.json()["error"]["message"],
    ) == (400, 400, "invalid_request_error", "invalid_request_error", True, True)


@pytest.mark.asyncio
async def test_responses_payload_forces_codex_transport_and_forwards_session() -> None:
    # Arrange
    backend = _RecordingBackend()
    # Act
    async with _serving_codex(backend) as client:
        response = await client.post(
            "/v1/responses",
            json={"model": "gpt-5.6-sol", "input": "Hello", "stream": False},
            headers={
                "x-api-key": "relay-secret",
                "x-session-id": "sac:scitex-hub:gpt-sol",
            },
        )
    # Assert: the Codex transport is streaming-only and store-free, the
    # shorthand input is expanded, and the session reaches the transport.
    sent = backend.requests[0]
    assert (
        response.status_code,
        sent["payload"]["stream"],
        sent["payload"]["store"],
        sent["payload"]["input"],
        sent["session_id"],
    ) == (
        200,
        True,
        False,
        [{"role": "user", "content": [{"type": "input_text", "text": "Hello"}]}],
        "sac:scitex-hub:gpt-sol",
    )


@pytest.mark.asyncio
async def test_nonstream_responses_relays_the_upstream_status() -> None:
    # Arrange
    backend = _FailingBackend(RateLimitError("Codex account is rate limited"))
    # Act
    async with _serving_codex(backend) as client:
        response = await client.post(
            "/v1/responses",
            json={"model": "gpt-5.6-sol", "input": "Hello", "stream": False},
            headers={"Authorization": "Bearer relay-secret"},
        )
    # Assert
    assert (
        response.status_code,
        response.json()["error"]["message"],
        response.json()["error"]["code"],
    ) == (429, "Codex account is rate limited", 429)


@pytest.mark.asyncio
async def test_nonstream_responses_reports_a_failed_event() -> None:
    # Arrange: the upstream turn dies after it started — the client must hear
    # the upstream's wording, not "ended without response.completed".
    backend = _FailureEventBackend(
        {
            "type": "response.failed",
            "response": {"error": {"message": "upstream quota exhausted"}},
        }
    )
    # Act
    async with _serving_codex(backend) as client:
        response = await client.post(
            "/v1/responses",
            json={"model": "gpt-5.6-sol", "input": "Hello", "stream": False},
            headers={"Authorization": "Bearer relay-secret"},
        )
    # Assert
    assert (
        response.status_code,
        response.json()["error"]["type"],
        response.json()["error"]["message"],
    ) == (503, "api_error", "upstream quota exhausted")


@pytest.mark.asyncio
async def test_stream_responses_keeps_the_upstream_status_in_the_error_frame() -> None:
    # Arrange
    backend = _FailingBackend(RateLimitError("Codex account is rate limited"))
    # Act
    async with _serving_codex(backend) as client:
        response = await client.post(
            "/v1/responses",
            json={"model": "gpt-5.6-sol", "input": "Hello", "stream": True},
            headers={"Authorization": "Bearer relay-secret"},
        )
    # Assert: a stream that fails upstream carries the real status, exactly as
    # the non-streaming branch of the same route does.
    payload = _sse_error_payload(response.text)
    assert (
        response.status_code,
        "event: error" in response.text,
        payload["error"]["message"],
        payload["error"]["code"],
    ) == (200, True, "Codex account is rate limited", 429)


@pytest.mark.asyncio
async def test_stream_responses_forwards_a_failed_event_verbatim() -> None:
    # Arrange: a native Responses client sees the upstream's own failure frame.
    event = {
        "type": "response.failed",
        "response": {"error": {"message": "upstream quota exhausted"}},
    }
    backend = _FailureEventBackend(event)
    # Act
    async with _serving_codex(backend) as client:
        response = await client.post(
            "/v1/responses",
            json={"model": "gpt-5.6-sol", "input": "Hello", "stream": True},
            headers={"Authorization": "Bearer relay-secret"},
        )
    # Assert
    assert (
        response.status_code,
        "event: response.failed" in response.text,
        _sse_error_payload(response.text) == event,
    ) == (200, True, True)


@pytest.mark.asyncio
async def test_count_tokens_is_authenticated_and_positive(client) -> None:
    # Arrange
    # Act
    response = await client.post(
        "/v1/messages/count_tokens",
        content=json.dumps(_body(stream=False)),
        headers={"x-api-key": "relay-secret", "content-type": "application/json"},
    )
    # Assert
    assert (response.status_code, response.json()["input_tokens"] > 0) == (200, True)


def test_created_app_is_accepted_by_uvicorn_config(app) -> None:
    """The gateway CLI hands ``create_app``'s result straight to uvicorn."""
    # Arrange
    uvicorn = pytest.importorskip("uvicorn")
    # Act
    config = uvicorn.Config(app)
    # Assert
    assert config.app is app


# ---------------------------------------------------------------- inference
# The same app, an InferenceBackend behind it, and a REAL upstream listener.


def _relay_body() -> dict:
    return {
        "model": "local-model",
        "max_tokens": 8,
        "system": "Top",
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Available agent types for the Agent tool"},
        ],
    }


@asynccontextmanager
async def _serving(backend: InferenceBackend):
    app = create_app(backend, api_key="relay-secret")
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gateway.test"
        ) as test_client:
            yield test_client


@pytest.mark.asyncio
async def test_relay_app_serves_messages_from_the_upstream_pool(
    upstream_factory,
) -> None:
    # Arrange
    reply = b'{"id":"msg_1","type":"message","role":"assistant","content":[]}'
    upstream = upstream_factory(chunks=(reply,))
    backend = InferenceBackend(InferenceUpstreamPool.from_urls(upstream.url))
    # Act
    async with _serving(backend) as test_client:
        response = await test_client.post(
            "/v1/messages?beta=true",
            json=_relay_body(),
            headers={"x-api-key": "relay-secret"},
        )
    forwarded = json.loads(upstream.requests[0]["body"])
    # Assert
    assert (
        response.status_code,
        response.content,
        upstream.requests[0]["path"],
        [message["role"] for message in forwarded["messages"]],
    ) == (200, reply, "/v1/messages?beta=true", ["user"])


@pytest.mark.asyncio
async def test_authenticated_drain_closes_admission_and_health_reports_it(
    upstream_factory,
) -> None:
    # Arrange
    upstream = upstream_factory(chunks=(b"{}",))
    backend = InferenceBackend(InferenceUpstreamPool.from_urls(upstream.url))

    # Act
    async with _serving(backend) as test_client:
        denied = await test_client.post("/admin/drain")
        drained = await test_client.post(
            "/admin/drain", headers={"x-api-key": "relay-secret"}
        )
        health = await test_client.get("/health")
        refused = await test_client.post(
            "/v1/messages",
            json=_relay_body(),
            headers={"x-api-key": "relay-secret"},
        )

    # Assert
    assert (
        denied.status_code,
        drained.json(),
        health.status_code,
        health.json()["status"],
        health.json()["draining"],
        health.json()["ready"],
        refused.status_code,
    ) == (
        401,
        {"draining": True, "ready": False, "in_flight": 0, "queued": 0},
        503,
        "draining",
        True,
        False,
        503,
    )


@pytest.mark.asyncio
async def test_authenticated_resume_reopens_admission(upstream_factory) -> None:
    # Arrange
    upstream = upstream_factory(chunks=(b"{}",))
    backend = InferenceBackend(InferenceUpstreamPool.from_urls(upstream.url))

    # Act
    async with _serving(backend) as test_client:
        await test_client.post("/admin/drain", headers={"x-api-key": "relay-secret"})
        resumed = await test_client.post(
            "/admin/resume", headers={"x-api-key": "relay-secret"}
        )
        response = await test_client.post(
            "/v1/messages",
            json=_relay_body(),
            headers={"x-api-key": "relay-secret"},
        )

    # Assert
    assert (resumed.json(), response.status_code) == (
        {"draining": False, "ready": True, "in_flight": 0, "queued": 0},
        200,
    )


@pytest.mark.asyncio
async def test_admin_status_is_authenticated_and_reports_observed_metrics(
    upstream_factory,
) -> None:
    # Arrange
    reply = json.dumps(
        {
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 3,
                "prompt_tokens_details": {"cached_tokens": 8},
            },
            "sglext": {"cached_tokens_details": {"device": 5, "host": 2, "storage": 1}},
        }
    ).encode()
    upstream = upstream_factory(chunks=(reply,))
    lines: list[str] = []
    backend = InferenceBackend(
        InferenceUpstreamPool.from_urls(upstream.url),
        journal=lines.append,
        health_probe_timeout_s=MUST_HAPPEN_S,
    )

    # Act
    async with _serving(backend) as test_client:
        denied = await test_client.get("/admin/status")
        served = await test_client.post(
            "/v1/messages",
            json=_relay_body(),
            headers={
                "x-api-key": "relay-secret",
                "x-scitex-session-id": "agent/private-session",
                "x-scitex-agent-id": "scholar-01",
            },
        )
        status = await test_client.get(
            "/admin/status", headers={"x-api-key": "relay-secret"}
        )
        health = await test_client.get("/health")

    # Assert
    payload = status.json()
    cumulative = payload["admission"]["cumulative"]
    lifecycle = payload["request_lifecycle"]
    request = lifecycle["requests"][0]
    assert (
        denied.status_code,
        served.status_code,
        status.status_code,
        payload["schema_version"],
        payload["provider"],
        payload["admission"]["admitted"],
        payload["admission"]["queued"],
        cumulative["admissions_total"],
        cumulative["observed_streams_total"],
        cumulative["ttft_samples"],
        cumulative["reported_output_tokens_total"],
        cumulative["cached_tokens_total"],
        cumulative["cache_device_tokens_total"],
        cumulative["cache_host_tokens_total"],
        cumulative["cache_storage_tokens_total"],
        lifecycle["active"],
        lifecycle["terminal_total"],
        request["phase"],
        request["cache"]["cache_tier"],
        len(request["agent_label"]),
        served.headers["x-scitex-agent-label"] == request["agent_label"],
        served.headers["x-scitex-session-label"] == request["session_label"],
        health.json()["request_lifecycle"]["terminal_total"],
        "x-scitex-agent-id" not in upstream.requests[0]["headers"],
        any("phase=admission_queued" in line for line in lines),
        any("phase=upstream_inflight" in line for line in lines),
        any(
            "phase=completed" in line and "device_cached_tokens=5" in line
            for line in lines
        ),
        "scholar-01" not in "\n".join(lines),
        "private-session" not in json.dumps(payload),
    ) == (
        401,
        200,
        200,
        3,
        "inference-upstream",
        0,
        0,
        1,
        1,
        1,
        3,
        8,
        5,
        2,
        1,
        0,
        {"completed": 1},
        "completed",
        "storage",
        12,
        True,
        True,
        {"completed": 1},
        True,
        True,
        True,
        True,
        True,
        True,
    )


@pytest.mark.asyncio
async def test_drain_barrier_refuses_racing_request_and_drains_owned_work(
    upstream_factory,
) -> None:
    # Arrange
    release_upstream = threading.Event()
    upstream = upstream_factory(block_until=release_upstream, block_path="/v1/messages")
    pool = InferenceUpstreamPool.from_urls(
        upstream.url, capacity_per_upstream=1, max_queue_size=1
    )
    backend = InferenceBackend(pool)

    # Act
    async with _serving(backend) as test_client:
        admitted_task = asyncio.create_task(
            test_client.post(
                "/v1/messages",
                json=_relay_body(),
                headers={"x-api-key": "relay-secret", "x-session-id": "owned"},
            )
        )
        upstream_started = await asyncio.to_thread(
            upstream.request_started.wait, MUST_HAPPEN_S
        )
        queued_task = asyncio.create_task(
            test_client.post(
                "/v1/messages",
                json=_relay_body(),
                headers={"x-api-key": "relay-secret", "x-session-id": "queued"},
            )
        )
        await until(lambda: pool.upstreams[0].queued == 1)
        drain_task = asyncio.create_task(
            test_client.post(
                f"/admin/drain?timeout_s={MUST_HAPPEN_S}",
                headers={"x-api-key": "relay-secret"},
            )
        )
        await until(lambda: pool.draining)
        racing = await test_client.post(
            "/v1/messages",
            json=_relay_body(),
            headers={"x-api-key": "relay-secret", "x-session-id": "racing"},
        )
        queued = await asyncio.wait_for(queued_task, MUST_HAPPEN_S)
        health = await test_client.get("/health")
        barrier_waiting = not drain_task.done()
        release_upstream.set()
        admitted = await asyncio.wait_for(admitted_task, MUST_HAPPEN_S)
        drained = await asyncio.wait_for(drain_task, MUST_HAPPEN_S)

    # Assert
    assert (
        upstream_started,
        racing.status_code,
        queued.status_code,
        sum(request["path"] == "/v1/messages" for request in upstream.requests),
        barrier_waiting,
        health.status_code,
        health.json()["ready"],
        health.json()["draining"],
        health.json()["in_flight"],
        health.json()["queued"],
        admitted.status_code,
        drained.status_code,
        drained.json(),
    ) == (
        True,
        503,
        503,
        1,
        True,
        503,
        False,
        True,
        1,
        0,
        200,
        200,
        {"draining": True, "ready": False, "in_flight": 0, "queued": 0},
    )


@pytest.mark.asyncio
async def test_drain_timeout_fails_closed_with_deterministic_health(
    upstream_factory,
) -> None:
    # Arrange
    upstream = upstream_factory(chunks=(b"{}",))
    pool = InferenceUpstreamPool.from_urls(upstream.url)
    owned = await pool.acquire("owned")
    backend = InferenceBackend(pool)

    # Act
    async with _serving(backend) as test_client:
        timed_out = await test_client.post(
            "/admin/drain?timeout_s=0.01",
            headers={"x-api-key": "relay-secret"},
        )
        health = await test_client.get("/health")
        refused = await test_client.post(
            "/v1/messages",
            json=_relay_body(),
            headers={"x-api-key": "relay-secret", "x-session-id": "after-timeout"},
        )
        await pool.release(owned, session_id="owned")

    # Assert
    assert (
        timed_out.status_code,
        timed_out.json()["error"]["type"],
        timed_out.json()["draining"],
        timed_out.json()["ready"],
        timed_out.json()["in_flight"],
        health.status_code,
        health.json()["status"],
        health.json()["ready"],
        refused.status_code,
        sum(request["path"] == "/v1/messages" for request in upstream.requests),
    ) == (409, "drain_timeout", True, False, 1, 503, "draining", False, 503, 0)


@pytest.mark.asyncio
async def test_relay_app_streams_sse_from_the_upstream(upstream_factory) -> None:
    # Arrange
    frames = (
        b'event: message_start\ndata: {"type":"message_start"}\n\n',
        b'event: content_block_delta\ndata: {"delta":{"text":"Hi"}}\n\n',
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    )
    upstream = upstream_factory(content_type="text/event-stream", chunks=frames)
    backend = InferenceBackend(InferenceUpstreamPool.from_urls(upstream.url))
    # Act
    async with _serving(backend) as test_client:
        response = await test_client.post(
            "/v1/messages",
            json={**_relay_body(), "stream": True},
            headers={"x-api-key": "relay-secret"},
        )
    # Assert
    assert (
        response.status_code,
        response.headers["content-type"].startswith("text/event-stream"),
        response.content,
    ) == (200, True, b"".join(frames))


@pytest.mark.asyncio
async def test_relay_app_refuses_with_inference_wording_when_no_upstream_answers(
    dead_url_factory,
) -> None:
    # Arrange
    backend = InferenceBackend(InferenceUpstreamPool.from_urls(dead_url_factory()))
    # Act
    async with _serving(backend) as test_client:
        response = await test_client.post(
            "/v1/messages", json=_relay_body(), headers={"x-api-key": "relay-secret"}
        )
    error = response.json()["error"]
    # Assert
    assert (
        response.status_code,
        error["type"],
        error["message"].startswith("No inference upstream answered"),
        "account" in error["message"].lower(),
    ) == (502, "upstream_unreachable", True, False)


@pytest.mark.asyncio
async def test_relay_app_still_requires_the_api_key(upstream_factory) -> None:
    # Arrange
    upstream = upstream_factory()
    backend = InferenceBackend(InferenceUpstreamPool.from_urls(upstream.url))
    # Act
    async with _serving(backend) as test_client:
        response = await test_client.post("/v1/messages", json=_relay_body())
    # Assert
    assert (response.status_code, len(upstream.requests)) == (401, 0)


@pytest.mark.asyncio
async def test_relay_app_health_names_the_upstreams(upstream_factory) -> None:
    # Arrange
    upstream = upstream_factory()
    backend = InferenceBackend(
        InferenceUpstreamPool.from_specs(
            (
                SimpleNamespace(
                    label="qwen-tp2",
                    url=upstream.url,
                    token_capacity=1_600_000,
                ),
            )
        ),
        health_probe_timeout_s=MUST_HAPPEN_S,
    )
    # Act
    async with _serving(backend) as test_client:
        response = await test_client.get("/health")
    payload = response.json()
    member = payload["members"][0]
    # Assert
    assert (
        payload["status"],
        payload["health_strategy"],
        payload["upstreams"],
        payload["configured_members"],
        payload["admission_eligible_members"],
        payload["reachable_members"],
        payload["active_members"],
        member["url"],
        member["label"],
        member["token_capacity"],
        member["configured"],
        member["admission_eligible"],
        member["reachable"],
        member["active"],
        member["reachability"]["reason"],
    ) == (
        "ok",
        "local_control_plane",
        [upstream.url],
        1,
        1,
        1,
        1,
        upstream.url,
        "qwen-tp2",
        1_600_000,
        True,
        True,
        True,
        True,
        "responded",
    )


@pytest.mark.asyncio
async def test_relay_health_degrades_after_consecutive_unreachable_observations() -> (
    None
):
    # Arrange
    async def unreachable(_url: str, _timeout_s: float) -> UpstreamReachability:
        return UpstreamReachability(
            False, "connection_refused", 1.2, "2026-09-12T00:00:00Z"
        )

    backend = InferenceBackend(
        InferenceUpstreamPool.from_urls("http://127.0.0.1:18773"),
        health_probe=unreachable,
        health_cache_ttl_s=0,
    )
    # Act
    async with _serving(backend) as test_client:
        first = await test_client.get("/health")
        response = await test_client.get("/health")
    first_payload = first.json()
    payload = response.json()
    # Assert
    assert (
        response.status_code,
        first.status_code,
        first_payload["members"][0]["reachable"],
        first_payload["members"][0]["ready"],
        first_payload["members"][0]["reachability"]["consecutive_failures"],
        payload["status"],
        payload["reason"],
        payload["configured_members"],
        payload["admission_eligible_members"],
        payload["reachable_members"],
        payload["active_members"],
        payload["members"][0]["reachability"]["reason"],
    ) == (
        503,
        503,
        False,
        False,  # a refused connection closes the member at once
        1,
        "degraded",
        "no_inference_upstream_reachable",
        1,
        0,
        0,
        0,
        "connection_refused",
    )


@pytest.mark.asyncio
async def test_relay_health_clears_recovered_cooldown_and_wakes_waiter() -> None:
    # Arrange
    async def reachable(_url: str, _timeout_s: float) -> UpstreamReachability:
        return UpstreamReachability(True, "responded", 2.4, "2026-09-12T00:00:00Z", 200)

    pool = InferenceUpstreamPool.from_urls(
        "http://127.0.0.1:18773", capacity_per_upstream=1
    )
    admitted = await pool.acquire("first")
    waiting = asyncio.create_task(pool.acquire("second"))
    await until(lambda: pool.upstreams[0].queued == 1)
    await pool.cool_down(pool.upstreams[0], 30)
    await pool.release(admitted)
    backend = InferenceBackend(pool, health_probe=reachable)
    # Act
    async with _serving(backend) as test_client:
        response = await test_client.get("/health")
        recovered = await asyncio.wait_for(waiting, timeout=MUST_HAPPEN_S)
    payload = response.json()
    member = payload["members"][0]
    await pool.release(recovered)
    # Assert
    assert (
        response.status_code,
        payload["status"],
        payload["reachable_members"],
        payload["admission_eligible_members"],
        payload["active_members"],
        member["reachable"],
        member["admission_eligible"],
        pool.upstreams[0].cooldown_until,
    ) == (
        200,
        "ok",
        1,
        1,
        1,
        True,
        True,
        0.0,
    )


@pytest.mark.asyncio
async def test_relay_health_failed_probe_preserves_cooldown() -> None:
    # Arrange
    async def failed(_url: str, _timeout_s: float) -> UpstreamReachability:
        return UpstreamReachability(
            False, "connection_refused", 1.1, "2026-09-12T00:00:00Z"
        )

    pool = InferenceUpstreamPool.from_urls("http://127.0.0.1:18773")
    await pool.cool_down(pool.upstreams[0], 30)
    cooldown_until = pool.upstreams[0].cooldown_until
    backend = InferenceBackend(pool, health_probe=failed, health_failure_threshold=1)
    # Act
    async with _serving(backend) as test_client:
        response = await test_client.get("/health")
    # Assert
    assert (response.status_code, pool.upstreams[0].cooldown_until) == (
        503,
        cooldown_until,
    )


@pytest.mark.asyncio
async def test_relay_health_timeout_probe_preserves_cooldown() -> None:
    # Arrange
    async def timed_out(_url: str, _timeout_s: float) -> UpstreamReachability:
        return UpstreamReachability(False, "timeout", 1_000.0, "2026-09-12T00:00:00Z")

    pool = InferenceUpstreamPool.from_urls("http://127.0.0.1:18773")
    await pool.cool_down(pool.upstreams[0], 30)
    cooldown_until = pool.upstreams[0].cooldown_until
    backend = InferenceBackend(pool, health_probe=timed_out, health_failure_threshold=1)
    # Act
    async with _serving(backend) as test_client:
        response = await test_client.get("/health")
    # Assert
    assert (response.status_code, pool.upstreams[0].cooldown_until) == (
        503,
        cooldown_until,
    )


@pytest.mark.asyncio
async def test_recovery_probe_cannot_clear_a_newer_concurrent_failure() -> None:
    # Arrange
    started = asyncio.Event()
    finish = asyncio.Event()

    async def delayed_recovery(_url: str, _timeout_s: float) -> UpstreamReachability:
        started.set()
        await finish.wait()
        return UpstreamReachability(True, "responded", 2.4, "2026-09-12T00:00:00Z", 200)

    pool = InferenceUpstreamPool.from_urls("http://127.0.0.1:18773")
    upstream = pool.upstreams[0]
    await pool.cool_down(upstream, 30)
    backend = InferenceBackend(pool, health_probe=delayed_recovery)
    probe = asyncio.create_task(backend.probe_upstreams())
    await started.wait()
    await pool.cool_down(upstream, 60)
    newer_cooldown = upstream.cooldown_until
    finish.set()
    # Act
    await probe
    # Assert
    assert (upstream.cooldown_generation, upstream.cooldown_until) == (
        2,
        newer_cooldown,
    )


@pytest.mark.asyncio
async def test_concurrent_health_callers_share_one_probe_generation() -> None:
    # Arrange
    called = 0
    started = asyncio.Event()
    finish = asyncio.Event()

    async def slow_probe(_url: str, _timeout_s: float) -> UpstreamReachability:
        nonlocal called
        called += 1
        started.set()
        await finish.wait()
        return UpstreamReachability(True, "responded", 1.0, "2026-09-12T00:00:00Z", 200)

    backend = InferenceBackend(
        InferenceUpstreamPool.from_urls("http://127.0.0.1:18773"),
        health_probe=slow_probe,
    )
    tasks = [asyncio.create_task(backend.probe_upstreams()) for _ in range(25)]
    await started.wait()
    finish.set()
    # Act
    results = await asyncio.gather(*tasks)
    cached = await backend.probe_upstreams()
    # Assert
    assert (
        called,
        len(results),
        all(result[0].reachable for result in results),
        cached[0].reachable,
    ) == (
        1,
        25,
        True,
        True,
    )


@pytest.mark.asyncio
async def test_injected_health_probe_obeys_python_310_end_to_end_timeout() -> None:
    # Arrange
    cancelled = asyncio.Event()

    async def stalled(_url: str, _timeout_s: float) -> UpstreamReachability:
        try:
            await asyncio.sleep(60)
        finally:
            cancelled.set()
        raise AssertionError("unreachable")

    backend = InferenceBackend(
        InferenceUpstreamPool.from_urls("http://127.0.0.1:18773"),
        health_probe=stalled,
        health_probe_timeout_s=0.01,
        health_failure_threshold=1,
    )
    # Act
    result = (await backend.probe_upstreams())[0]
    # Assert
    assert (result.reason, result.readiness, cancelled.is_set()) == (
        "timeout",
        False,
        True,
    )


@pytest.mark.asyncio
async def test_relay_health_exposes_live_admission_counts(upstream_factory) -> None:
    # Arrange
    upstream = upstream_factory()
    pool = InferenceUpstreamPool.from_urls(
        upstream.url,
        capacity_per_upstream=1,
        max_queue_size=1,
    )
    # The counting assertions do not depend on probe latency; give the live
    # loopback probe a generous budget so CI load cannot fence the member
    # (1s default) and turn the queued waiter into an unreachable error.
    backend = InferenceBackend(pool, health_probe_timeout_s=MUST_HAPPEN_S)
    admitted = await pool.acquire("first")
    waiting = asyncio.create_task(pool.acquire("second"))
    await until(lambda: pool.upstreams[0].queued == 1)

    # Act
    async with _serving(backend) as test_client:
        response = await test_client.get("/health")
        waiting.cancel()
        with suppress(asyncio.CancelledError):
            await waiting
        await pool.release(admitted)

    # Assert
    member = response.json()["members"][0]
    assert (
        member["url"],
        member["active"],
        member["in_flight"],
        member["queued"],
        member["capacity"],
    ) == (upstream.url, True, 1, 1, 1)


@pytest.mark.asyncio
async def test_relay_health_exposes_live_token_admission_counts(
    upstream_factory,
) -> None:
    # Arrange
    upstream = upstream_factory()
    pool = InferenceUpstreamPool.from_urls(
        upstream.url, token_capacity_per_upstream=1_000
    )
    # Same generous probe budget as the admission-counts test above: this
    # test also holds a queued waiter across a live /health probe.
    backend = InferenceBackend(pool, health_probe_timeout_s=MUST_HAPPEN_S)
    admitted = await pool.acquire("first", input_tokens=700)
    waiting = asyncio.create_task(pool.acquire("second", input_tokens=400))
    await until(lambda: pool.upstreams[0].queued == 1)

    # Act
    async with _serving(backend) as test_client:
        response = await test_client.get("/health")
        waiting.cancel()
        with suppress(asyncio.CancelledError):
            await waiting
        await pool.release(admitted, input_tokens=700)

    # Assert
    assert (
        response.json()["input_tokens_in_flight"],
        response.json()["input_tokens_queued"],
        response.json()["members"][0]["token_capacity"],
    ) == (700, 400, 1_000)


@pytest.mark.asyncio
async def test_relay_lifespan_closes_admission_on_shutdown(upstream_factory) -> None:
    # Arrange
    pool = InferenceUpstreamPool.from_urls(upstream_factory().url)
    backend = InferenceBackend(pool)

    # Act
    async with _serving(backend):
        pass

    # Assert
    with pytest.raises(InferenceAdmissionError, match="shutting down"):
        await pool.acquire("after-shutdown")


@pytest.mark.asyncio
async def test_relay_returns_503_when_the_bounded_queue_is_full(
    upstream_factory,
) -> None:
    # Arrange
    upstream = upstream_factory()
    pool = InferenceUpstreamPool.from_urls(
        upstream.url, capacity_per_upstream=1, max_queue_size=0
    )
    admitted = await pool.acquire("occupying")
    backend = InferenceBackend(pool)

    # Act
    async with _serving(backend) as test_client:
        response = await test_client.post(
            "/v1/messages",
            json=_relay_body(),
            headers={"x-api-key": "relay-secret", "x-session-id": "overload"},
        )
        await pool.release(admitted)

    # Assert
    assert (
        response.status_code,
        response.json()["error"]["type"],
        len(upstream.requests),
    ) == (503, "inference_admission", 0)


@pytest.mark.asyncio
async def test_sigterm_closes_queue_before_uvicorn_drains_admitted_request(
    upstream_factory,
) -> None:
    # Arrange
    release_upstream = threading.Event()
    upstream = upstream_factory(block_until=release_upstream)
    pool = InferenceUpstreamPool.from_urls(
        upstream.url, capacity_per_upstream=1, max_queue_size=1
    )
    app = create_app(InferenceBackend(pool), api_key="relay-secret")
    server = _build_uvicorn_server(
        app,
        host="127.0.0.1",
        port=0,
        log_level="warning",
        timeout_graceful_shutdown=int(MUST_HAPPEN_S),
    )
    serve_task = asyncio.create_task(server.serve())
    await until(lambda: server.started)
    port = server.servers[0].sockets[0].getsockname()[1]

    # Act
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
        admitted_task = asyncio.create_task(
            client.post(
                "/v1/messages",
                json=_relay_body(),
                headers={"x-api-key": "relay-secret", "x-session-id": "admitted"},
            )
        )
        started = await asyncio.to_thread(upstream.request_started.wait, MUST_HAPPEN_S)
        queued_task = asyncio.create_task(
            client.post(
                "/v1/messages",
                json=_relay_body(),
                headers={"x-api-key": "relay-secret", "x-session-id": "queued"},
            )
        )
        await until(lambda: pool.upstreams[0].queued == 1)
        server.handle_exit(signal.SIGTERM, None)
        # Uvicorn re-raises captured OS signals after ``serve`` returns. This
        # test invokes the real handler directly, so consume that bookkeeping
        # entry rather than terminating the pytest process afterward.
        server._captured_signals.clear()
        queued_response = await asyncio.wait_for(queued_task, timeout=MUST_HAPPEN_S)
        draining = not serve_task.done()
        release_upstream.set()
        admitted_response = await asyncio.wait_for(admitted_task, timeout=MUST_HAPPEN_S)
        await asyncio.wait_for(serve_task, timeout=MUST_HAPPEN_S)

    # Assert
    assert (
        started,
        queued_response.status_code,
        queued_response.json()["error"]["type"],
        draining,
        admitted_response.status_code,
        serve_task.done(),
    ) == (True, 503, "inference_admission", True, 200, True)


@pytest.mark.asyncio
async def test_rollout_sigterm_drains_admitted_and_queued_without_503(
    upstream_factory,
) -> None:
    # Arrange
    release_first = threading.Event()
    upstream = upstream_factory(block_until=release_first)
    pool = InferenceUpstreamPool.from_urls(
        upstream.url, capacity_per_upstream=1, max_queue_size=1
    )
    app = create_app(InferenceBackend(pool), api_key="relay-secret")
    server = _build_uvicorn_server(
        app,
        close_admission_on_shutdown=False,
        host="127.0.0.1",
        port=0,
        log_level="warning",
        timeout_graceful_shutdown=int(MUST_HAPPEN_S),
    )
    serve_task = asyncio.create_task(server.serve())
    await until(lambda: server.started)
    port = server.servers[0].sockets[0].getsockname()[1]

    # Act
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
        admitted_task = asyncio.create_task(
            client.post(
                "/v1/messages",
                json=_relay_body(),
                headers={"x-api-key": "relay-secret", "x-session-id": "admitted"},
            )
        )
        await asyncio.to_thread(upstream.request_started.wait, MUST_HAPPEN_S)
        queued_task = asyncio.create_task(
            client.post(
                "/v1/messages",
                json=_relay_body(),
                headers={"x-api-key": "relay-secret", "x-session-id": "queued"},
            )
        )
        await until(lambda: pool.upstreams[0].queued == 1)
        server.handle_exit(signal.SIGTERM, None)
        server._captured_signals.clear()
        still_queued = not queued_task.done()
        release_first.set()
        admitted = await asyncio.wait_for(admitted_task, MUST_HAPPEN_S)
        queued = await asyncio.wait_for(queued_task, MUST_HAPPEN_S)
        await asyncio.wait_for(serve_task, MUST_HAPPEN_S)

    # Assert
    assert (
        still_queued,
        admitted.status_code,
        queued.status_code,
        len(upstream.requests),
        serve_task.done(),
    ) == (True, 200, 200, 2, True)


def test_an_older_uvicorn_gets_no_notice_period() -> None:
    # Arrange
    class OlderConfig:
        def __init__(self, app, port=0): ...

    # Act
    kwargs = _supported(OlderConfig, {"port": 1, "timeout_lame_duck": 10})

    # Assert
    assert kwargs == {"port": 1}


@pytest.mark.skipif(
    "timeout_lame_duck" not in inspect.signature(uvicorn.Config).parameters,
    reason="needs uvicorn 0.57, which needs Python 3.11",
)
@pytest.mark.asyncio
async def test_rollout_sigterm_tells_a_kept_connection_to_connect_again(
    upstream_factory,
) -> None:
    # Arrange: a caller whose connection stays open between two questions
    pool = InferenceUpstreamPool.from_urls(upstream_factory().url)
    server = _build_uvicorn_server(
        create_app(InferenceBackend(pool), api_key="relay-secret"),
        close_admission_on_shutdown=False,
        host="127.0.0.1",
        port=0,
        log_level="warning",
        timeout_lame_duck=3,
    )
    serve_task = asyncio.create_task(server.serve())
    await until(lambda: server.started)
    port = server.servers[0].sockets[0].getsockname()[1]
    ask = {
        "url": "/v1/messages",
        "json": _relay_body(),
        "headers": {"x-api-key": "relay-secret"},
    }

    # Act
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
        before = await client.post(**ask)
        server.handle_exit(signal.SIGTERM, None)
        server._captured_signals.clear()
        await until(lambda: server.server_state.lame_duck)
        after = await client.post(**ask)
        await asyncio.wait_for(serve_task, MUST_HAPPEN_S)

    # Assert
    assert (
        before.status_code,
        before.headers.get("connection"),
        after.status_code,
        after.headers.get("connection"),
    ) == (200, None, 200, "close")


@pytest.mark.asyncio
async def test_health_and_operator_status_expose_exact_gateway_incarnation(
    upstream_factory,
) -> None:
    # Arrange
    identity = GatewayIdentity("commit-abc", "process-123", "generation-blue")
    app = create_app(
        InferenceBackend(InferenceUpstreamPool.from_urls(upstream_factory().url)),
        api_key="relay-secret",
        identity=identity,
    )

    # Act
    async with _serving(app.state.scitex_backend):
        # _serving constructs its own app, so exercise this exact app in-process.
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as exact:
            health = await exact.get("/health")
            status = await exact.get(
                "/admin/status", headers={"x-api-key": "relay-secret"}
            )

    # Assert
    assert (health.json()["gateway"], status.json()["gateway"]) == (
        identity.as_dict(),
        identity.as_dict(),
    )


@pytest.mark.asyncio
async def test_real_disconnect_before_headers_does_not_log_asgi_error(
    upstream_factory, caplog
) -> None:
    # Arrange: a real socket is required because ASGITransport does not emit
    # the http.disconnect event observed by Starlette in production.
    release_upstream = threading.Event()
    upstream = upstream_factory(
        block_until=release_upstream,
        abort_releases=True,
    )
    pool = InferenceUpstreamPool.from_urls(upstream.url)
    app = create_app(
        InferenceBackend(pool, continuation_qos_enabled=True),
        api_key="relay-secret",
    )
    server_errors: list[BaseException] = []

    class ObservedApp:
        state = app.state

        async def __call__(self, scope, receive, send) -> None:
            try:
                await app(scope, receive, send)
            except BaseException as exc:
                server_errors.append(exc)
                raise

    server = _build_uvicorn_server(
        ObservedApp(),
        host="127.0.0.1",
        port=0,
        log_level="error",
        timeout_graceful_shutdown=int(MUST_HAPPEN_S),
    )
    caplog.set_level(logging.ERROR, logger="uvicorn.error")
    serve_task = asyncio.create_task(server.serve())
    await until(lambda: server.started)
    port = server.servers[0].sockets[0].getsockname()[1]
    payload = json.dumps({"model": "m", "input": "cold", "stream": True}).encode()
    _, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(
        b"POST /v1/responses HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Content-Type: application/json\r\n"
        b"X-API-Key: relay-secret\r\n"
        b"X-SciTeX-Session-ID: cold\r\n"
        + f"Content-Length: {len(payload)}\r\n\r\n".encode()
        + payload
    )
    await writer.drain()
    started = await asyncio.to_thread(upstream.request_started.wait, MUST_HAPPEN_S)

    # Act
    writer.close()
    await writer.wait_closed()
    await until(
        lambda: len(upstream.requests) >= 2 and pool.status()[0]["in_flight"] == 0
    )
    server.should_exit = True
    await asyncio.wait_for(serve_task, timeout=MUST_HAPPEN_S)
    asgi_errors = [
        record.getMessage()
        for record in caplog.records
        if "Exception in ASGI application" in record.getMessage()
    ]

    # Assert
    assert (
        started,
        [request["path"] for request in upstream.requests],
        pool.status()[0]["in_flight"],
        server_errors,
        asgi_errors,
        serve_task.done(),
    ) == (True, ["/v1/responses", "/abort_request"], 0, [], [], True)


@pytest.mark.asyncio
async def test_real_disconnect_after_upstream_headers_aborts_before_downstream_200(
    upstream_factory, caplog
) -> None:
    """An upstream header without body data must not orphan admission.

    This reproduces the live SGLang failure observed on 2026-09-12: SGLang
    accepted a 637k-token request and returned HTTP headers, but its stream
    produced no body data.  The caller later disconnected while the gateway
    retained the slot indefinitely.
    """
    # Arrange
    release_body = threading.Event()
    upstream = upstream_factory(
        block_before_first_chunk=release_body,
        abort_releases=True,
    )
    pool = InferenceUpstreamPool.from_urls(upstream.url)
    app = create_app(
        InferenceBackend(pool, continuation_qos_enabled=True),
        api_key="relay-secret",
    )
    server = _build_uvicorn_server(
        app,
        host="127.0.0.1",
        port=0,
        log_level="error",
        timeout_graceful_shutdown=int(MUST_HAPPEN_S),
    )
    caplog.set_level(logging.ERROR, logger="uvicorn.error")
    serve_task = asyncio.create_task(server.serve())
    await until(lambda: server.started)
    port = server.servers[0].sockets[0].getsockname()[1]
    payload = json.dumps({"model": "m", "input": "cold", "stream": True}).encode()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(
        b"POST /v1/responses HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Content-Type: application/json\r\n"
        b"X-API-Key: relay-secret\r\n"
        b"X-SciTeX-Session-ID: cold\r\n"
        + f"Content-Length: {len(payload)}\r\n\r\n".encode()
        + payload
    )
    await writer.drain()
    headers_sent = await asyncio.to_thread(
        upstream.response_headers_sent.wait, MUST_HAPPEN_S
    )

    # Act
    # No downstream response headers are committed until the first upstream
    # body byte proves that the streaming path is alive.
    read_task = asyncio.create_task(reader.read(1))
    await asyncio.sleep(0.1)
    no_response_yet = not read_task.done()
    read_task.cancel()
    await asyncio.gather(read_task, return_exceptions=True)

    writer.close()
    await writer.wait_closed()
    await until(
        lambda: len(upstream.requests) >= 2 and pool.status()[0]["in_flight"] == 0
    )
    server.should_exit = True
    await asyncio.wait_for(serve_task, timeout=MUST_HAPPEN_S)

    # Assert
    assert (
        headers_sent,
        no_response_yet,
        [request["path"] for request in upstream.requests],
        pool.status()[0]["in_flight"],
    ) == (True, True, ["/v1/responses", "/abort_request"], 0)


@pytest.mark.asyncio
async def test_asgi_disconnect_removes_request_waiting_for_admission(
    upstream_factory,
) -> None:
    # Arrange
    upstream = upstream_factory()
    pool = InferenceUpstreamPool.from_urls(
        upstream.url,
        capacity_per_upstream=1,
        max_queue_size=1,
        token_capacity_per_upstream=1000,
    )
    occupying = await pool.acquire("occupying")
    app = create_app(InferenceBackend(pool), api_key="relay-secret")
    incoming: asyncio.Queue[dict] = asyncio.Queue()
    payload = json.dumps({"model": "m", "input": "queued", "stream": True}).encode()
    await incoming.put({"type": "http.request", "body": payload, "more_body": False})
    sent: list[dict] = []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/responses",
        "raw_path": b"/v1/responses",
        "query_string": b"",
        "headers": [
            (b"x-api-key", b"relay-secret"),
            (b"x-scitex-session-id", b"queued"),
            (b"content-type", b"application/json"),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("gateway.test", 80),
    }

    async def receive() -> dict:
        return await incoming.get()

    async def send(message: dict) -> None:
        sent.append(message)

    request_task = asyncio.create_task(app(scope, receive, send))
    await until(lambda: pool.status()[0]["queued"] == 1)

    # Act
    await incoming.put({"type": "http.disconnect"})
    await asyncio.wait_for(request_task, timeout=MUST_HAPPEN_S)
    state = pool.status()[0]
    await pool.release(occupying)

    # Assert
    assert (
        state["in_flight"],
        state["queued"],
        state["input_tokens_in_flight"],
        state["input_tokens_queued"],
        sent[0]["status"],
        len(upstream.requests),
    ) == (1, 0, 0, 0, 499, 0)


@pytest.mark.asyncio
async def test_relay_app_relays_get_paths_to_the_upstream(upstream_factory) -> None:
    # Arrange
    upstream = upstream_factory(chunks=(b'{"data":[]}',))
    backend = InferenceBackend(InferenceUpstreamPool.from_urls(upstream.url))
    # Act
    async with _serving(backend) as test_client:
        response = await test_client.get(
            "/v1/models", headers={"x-api-key": "relay-secret"}
        )
    # Assert
    assert (response.status_code, upstream.requests[0]["path"]) == (200, "/v1/models")


# ---------------------------------------------------------------------------
# The OpenAI protocol routes (2026-09-05, Codex).
# ---------------------------------------------------------------------------


def _chat_body() -> dict:
    return {
        "model": "local-model",
        "messages": [
            {"role": "system", "content": "Keep me"},
            {"role": "user", "content": "Hello"},
        ],
    }


@pytest.mark.asyncio
async def test_relay_app_serves_chat_completions_untouched(upstream_factory) -> None:
    # Arrange
    reply = b'{"id":"chatcmpl-1","object":"chat.completion","choices":[]}'
    upstream = upstream_factory(chunks=(reply,))
    backend = InferenceBackend(InferenceUpstreamPool.from_urls(upstream.url))
    # Act
    async with _serving(backend) as test_client:
        response = await test_client.post(
            "/v1/chat/completions",
            json=_chat_body(),
            headers={"Authorization": "Bearer relay-secret"},
        )
    forwarded = json.loads(upstream.requests[0]["body"])
    # Assert
    assert (
        response.status_code,
        response.content,
        upstream.requests[0]["path"],
        [message["role"] for message in forwarded["messages"]],
    ) == (200, reply, "/v1/chat/completions", ["system", "user"])


@pytest.mark.asyncio
async def test_relay_app_serves_responses(upstream_factory) -> None:
    # Arrange -- Codex's only wire_api in 0.153.4 is "responses".
    reply = b'{"id":"resp_1","object":"response","output":[]}'
    upstream = upstream_factory(chunks=(reply,))
    backend = InferenceBackend(InferenceUpstreamPool.from_urls(upstream.url))
    # Act
    async with _serving(backend) as test_client:
        response = await test_client.post(
            "/v1/responses",
            json={"model": "local-model", "instructions": "Keep me", "input": "Hello"},
            headers={"Authorization": "Bearer relay-secret"},
        )
    # Assert
    assert (response.status_code, response.content, upstream.requests[0]["path"]) == (
        200,
        reply,
        "/v1/responses",
    )


@pytest.mark.asyncio
async def test_relay_app_refuses_an_openai_route_in_the_openai_envelope(
    upstream_factory,
) -> None:
    # Arrange -- a wrong key must reach Codex as "Invalid API key", not as an
    # Anthropic envelope it cannot parse.
    upstream = upstream_factory()
    backend = InferenceBackend(InferenceUpstreamPool.from_urls(upstream.url))
    # Act
    async with _serving(backend) as test_client:
        response = await test_client.post(
            "/v1/responses",
            json={"model": "local-model", "input": "Hello"},
            headers={"Authorization": "Bearer wrong"},
        )
    # Assert
    assert (response.status_code, response.json()) == (
        401,
        {
            "error": {
                "message": "Invalid API key",
                "type": "authentication_error",
                "code": 401,
            }
        },
    )
