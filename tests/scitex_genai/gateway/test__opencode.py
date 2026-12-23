"""Tests for the OpenCode serve-harness backend (no network: stub client)."""

from __future__ import annotations

from typing import Any

import pytest
from _waits import MUST_HAPPEN_S

pytest.importorskip("fastapi")

from scitex_genai.gateway._opencode import (
    OpenCodeBackend,
    _text_of,
    openai_messages_to_text,
)
from scitex_genai.gateway._server import create_app


def test_openai_messages_to_text_flattens_string_content() -> None:
    # Arrange
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Reply OK"},
    ]
    # Act
    text = openai_messages_to_text(messages)
    # Assert
    assert text == "Be brief.\n\nReply OK"


def test_openai_messages_to_text_flattens_block_content() -> None:
    # Arrange
    messages = [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]
    # Act
    text = openai_messages_to_text(messages)
    # Assert
    assert text == "Hi"


def test_text_of_picks_first_text_part() -> None:
    # Arrange
    message = {"parts": [{"type": "step-start"}, {"type": "text", "text": "DONE"}]}
    # Act
    text = _text_of(message)
    # Assert
    assert text == "DONE"


def test_text_of_returns_empty_without_text_part() -> None:
    # Arrange
    message = {"parts": [{"type": "step-start"}]}
    # Act
    text = _text_of(message)
    # Assert
    assert text == ""


class _Response:
    def __init__(self, payload: dict, status: int = 200) -> None:
        self._payload = payload
        self.status_code = status
        self.text = str(payload)

    def json(self) -> dict:
        return self._payload


class _Client:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def post(self, url: str, json: dict, timeout: float) -> _Response:
        self.calls.append(url)
        if url.endswith("/session"):
            return _Response({"id": "ses_test123"})
        return _Response(
            {
                "info": {"modelID": "m1"},
                "parts": [{"type": "text", "text": "HELLO_BACK"}],
            }
        )

    def close(self) -> None:
        pass


def test_complete_returns_reply_text() -> None:
    # Arrange
    import asyncio

    backend = OpenCodeBackend()
    client = _Client()
    body = {"model": "m1", "messages": [{"role": "user", "content": "Hi"}]}
    # Act
    result = asyncio.run(backend.complete(body, client=client))
    # Assert
    assert result["text"] == "HELLO_BACK"


def test_complete_hits_session_endpoint_first() -> None:
    # Arrange
    import asyncio

    backend = OpenCodeBackend()
    client = _Client()
    body = {"model": "m1", "messages": [{"role": "user", "content": "Hi"}]}
    # Act
    asyncio.run(backend.complete(body, client=client))
    # Assert
    assert client.calls[0].endswith("/session")


def test_chat_completions_route_answers_reply() -> None:
    # Arrange
    from fastapi.testclient import TestClient

    backend = OpenCodeBackend()

    async def fake_complete(body: dict) -> dict:
        return {"text": "GW_OK", "model": "muse-spark-1.3-contributor-free"}

    backend.complete = fake_complete  # type: ignore[method-assign]
    try:
        app = create_app(backend, api_key="k")
        client = TestClient(app)
        # Act
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer k"},
            json={"model": "muse-spark-1.3-contributor-free", "messages": []},
        )
        # Assert
        assert response.json()["choices"][0]["message"]["content"] == "GW_OK"
    finally:
        pass


def test_chat_completions_route_status_ok() -> None:
    # Arrange
    from fastapi.testclient import TestClient

    backend = OpenCodeBackend()

    async def fake_complete(body: dict) -> dict:
        return {"text": "GW_OK", "model": "muse-spark-1.3-contributor-free"}

    backend.complete = fake_complete  # type: ignore[method-assign]
    app = create_app(backend, api_key="k")
    client = TestClient(app)
    # Act
    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer k"},
        json={"model": "muse-spark-1.3-contributor-free", "messages": []},
    )
    # Assert
    assert response.status_code == 200


def test_chat_completions_route_rejects_bad_key() -> None:
    # Arrange
    from fastapi.testclient import TestClient

    app = create_app(OpenCodeBackend(), api_key="k")
    client = TestClient(app)
    # Act
    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer wrong"},
        json={"model": "m", "messages": []},
    )
    # Assert
    assert response.status_code == 401


def _streaming_app() -> Any:
    from fastapi.testclient import TestClient  # noqa: F401

    backend = OpenCodeBackend()

    async def fake_complete(body: dict) -> dict:
        return {"text": "GW_OK", "model": "muse-spark-1.3-contributor-free"}

    backend.complete = fake_complete  # type: ignore[method-assign]
    return create_app(backend, api_key="k")


def _stream_response_parts() -> tuple[int, str, list[str], list[dict], list[dict]]:
    import json as _json

    from fastapi.testclient import TestClient

    client = TestClient(_streaming_app())
    # Act
    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer k"},
        json={
            "model": "muse-spark-1.3-contributor-free",
            "messages": [],
            "stream": True,
        },
    )
    frames = [frame for frame in response.text.split("\n\n") if frame.strip()]
    payloads = [
        _json.loads(frame.split("data:", 1)[1])
        for frame in frames[:-1]
        if frame.strip().startswith("data:")
    ]
    deltas = [p["choices"][0]["delta"] for p in payloads]
    return (
        response.status_code,
        response.headers["content-type"],
        frames,
        payloads,
        deltas,
    )


def test_stream_completions_report_success_status() -> None:
    # Arrange
    # Act
    status, _content_type, _frames, _payloads, _deltas = _stream_response_parts()
    # Assert
    assert status == 200


def test_stream_completions_use_event_stream_content_type() -> None:
    # Arrange
    # Act
    _status, content_type, _frames, _payloads, _deltas = _stream_response_parts()
    # Assert
    assert "text/event-stream" in content_type


def test_stream_completions_end_with_done_frame() -> None:
    # Arrange
    # Act
    _status, _content_type, frames, _payloads, _deltas = _stream_response_parts()
    # Assert
    assert frames[-1].strip() == "data: [DONE]"


def test_stream_completions_emit_sse_data_frames() -> None:
    # Arrange
    # Act
    _status, _content_type, _frames, payloads, _deltas = _stream_response_parts()
    # Assert
    assert payloads, "expected at least one SSE data frame"


def test_stream_completions_send_completion_chunk_objects() -> None:
    # Arrange
    # Act
    _status, _content_type, _frames, payloads, _deltas = _stream_response_parts()
    # Assert
    assert all(p["object"] == "chat.completion.chunk" for p in payloads)


def test_stream_completions_open_with_assistant_role() -> None:
    # Arrange
    # Act
    _status, _content_type, _frames, _payloads, deltas = _stream_response_parts()
    # Assert
    assert deltas[0] == {"role": "assistant"}


def test_stream_completions_deliver_reply_text_delta() -> None:
    # Arrange
    # Act
    _status, _content_type, _frames, _payloads, deltas = _stream_response_parts()
    # Assert
    assert {"content": "GW_OK"} in deltas


def test_stream_completions_mark_final_chunk_stop() -> None:
    # Arrange
    # Act
    _status, _content_type, _frames, payloads, _deltas = _stream_response_parts()
    # Assert
    assert payloads[-1]["choices"][0]["finish_reason"] == "stop"


def _nonstream_response_parts() -> tuple[int, str, dict]:
    from fastapi.testclient import TestClient

    client = TestClient(_streaming_app())
    # Act
    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer k"},
        json={"model": "muse-spark-1.3-contributor-free", "messages": []},
    )
    return (
        response.status_code,
        response.headers.get("content-type", ""),
        response.json(),
    )


def test_nonstream_completions_report_success_status() -> None:
    # Arrange
    # Act
    status, _content_type, _payload = _nonstream_response_parts()
    # Assert
    assert status == 200


def test_nonstream_completions_avoid_event_stream_content() -> None:
    # Arrange
    # Act
    _status, content_type, _payload = _nonstream_response_parts()
    # Assert
    assert "text/event-stream" not in content_type


def test_nonstream_completions_return_completion_object() -> None:
    # Arrange
    # Act
    _status, _content_type, payload = _nonstream_response_parts()
    # Assert
    assert payload["object"] == "chat.completion"


def test_nonstream_completions_return_reply_text() -> None:
    # Arrange
    # Act
    _status, _content_type, payload = _nonstream_response_parts()
    # Assert
    assert payload["choices"][0]["message"]["content"] == "GW_OK"


class _FailClient:
    def __init__(self, session_status: int, message_status: int) -> None:
        self._session_status = session_status
        self._message_status = message_status

    def post(self, url: str, json: dict, timeout: float) -> _Response:
        if url.endswith("/session"):
            if self._session_status >= 400:
                return _Response({"error": "denied"}, status=self._session_status)
            return _Response({"id": "ses_test123"})
        return _Response({"error": "limited"}, status=self._message_status)

    def close(self) -> None:
        pass


def test_complete_passes_session_error_status_through() -> None:
    # Arrange
    import asyncio

    from scitex_genai.gateway._errors import UpstreamError

    backend = OpenCodeBackend()
    body = {"model": "m1", "messages": [{"role": "user", "content": "Hi"}]}
    error_status = None
    # Act
    try:
        asyncio.run(backend.complete(body, client=_FailClient(403, 200)))
    except UpstreamError as error:
        error_status = error.status_code
    # Assert
    assert error_status == 403


def test_complete_passes_message_error_status_through() -> None:
    # Arrange
    import asyncio

    from scitex_genai.gateway._errors import UpstreamError

    backend = OpenCodeBackend()
    body = {"model": "m1", "messages": [{"role": "user", "content": "Hi"}]}
    error_status = None
    # Act
    try:
        asyncio.run(backend.complete(body, client=_FailClient(200, 429)))
    except UpstreamError as error:
        error_status = error.status_code
    # Assert
    assert error_status == 429


def test_backend_timeout_env_override() -> None:
    # Arrange
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    source_file = str(Path(sys.modules[OpenCodeBackend.__module__].__file__).resolve())
    import_paths = [str(Path(source_file).parents[2]), *sys.path]
    child_env = dict(os.environ, SCITEX_GENAI_SERVE_TIMEOUT_S="1800")
    child_code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "sys.path[:0] = json.loads(sys.argv[1])\n"
        "from scitex_genai.gateway import _opencode as mod\n"
        "print(json.dumps([mod.DEFAULT_SERVE_TIMEOUT_S, "
        "mod.OpenCodeBackend()._timeout_s, "
        "mod.OpenCodeBackend(timeout_s=60.0)._timeout_s, "
        "str(Path(mod.__file__).resolve())]))\n"
    )
    # Act
    child = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", child_code, json.dumps(import_paths)],
        env=child_env,
        capture_output=True,
        text=True,
        timeout=MUST_HAPPEN_S,
        check=False,
    )
    # Assert
    assert (child.returncode, child.stdout.strip(), child.stderr) == (
        0,
        json.dumps([1800.0, 1800.0, 60.0, source_file]),
        "",
    )
