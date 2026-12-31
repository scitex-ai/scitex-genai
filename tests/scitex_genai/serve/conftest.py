"""A stand-in for a model engine: a real HTTP server on a loopback port that answers as each test wants.

``answer(body)`` gives the reply to one chat request: an assistant message, ``(status, text)`` for an error, or one of
the two ways to never finish, ``HANG`` and ``DRIP``. Every engine asks for its key and repeats a wrong one in its
error, as some servers do.
"""

from __future__ import annotations

import http.server
import json
import threading
from collections.abc import Callable, Iterator

import pytest
from _waits import HOLD_S

ENGINE_KEY = "k" * 64
HANG = "hang"
DRIP = "drip"


def say(content: str | None, **more) -> dict:
    return {"role": "assistant", "content": content, **more}


def good(body: dict) -> dict:
    """A model that answers, calls the tool, and uses what the tool returned."""
    last = body["messages"][-1]
    if last["role"] == "tool":
        degrees = json.loads(last["content"])["temperature_celsius"]
        return say(f"It is {degrees}°C in Tokyo, with light rain.")
    if "tools" in body:
        function = {"name": "get_weather", "arguments": '{"city": "Tokyo"}'}
        call = {"id": "call-1", "type": "function", "function": function}
        return say(None, tool_calls=[call])
    if "2 + 3" in last["content"]:
        return say("2 + 3 is 5.")
    return say("A hash table maps keys to values. Looking up a key is fast.")


class _Handler(http.server.BaseHTTPRequestHandler):
    engine: "Engine"

    def _send(self, status: int, text: str) -> None:
        payload = text.encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _refused(self) -> bool:
        given = self.headers.get("Authorization", "")
        if not self.engine.asks_for_key or given == f"Bearer {ENGINE_KEY}":
            return False
        self._send(401, json.dumps({"error": f"wrong key: {given}"}))
        return True

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        if self.path == "/health":
            self._send(200, "")
        elif not self._refused():
            self._send(200, "{}")

    def do_POST(self) -> None:  # noqa: N802 (http.server API)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self._refused():
            return
        if self.path != "/v1/chat/completions":
            self._send(404, "")
            return
        self.engine.seen.append(body)
        reply = self.engine.answer(body)
        if reply == HANG:
            self.engine.closing.wait(timeout=HOLD_S)
        elif reply == DRIP:
            self._drip()
        elif isinstance(reply, tuple):
            self._send(*reply)
        else:
            choice = {"index": 0, "message": reply, "finish_reason": "stop"}
            usage = {"prompt_tokens": 9, "completion_tokens": 7}
            self._send(200, json.dumps({"choices": [choice], "usage": usage}))

    def _drip(self) -> None:
        """A byte now and then: each one comes in time, the whole answer never does."""
        self.send_response(200)
        self.end_headers()
        while not self.engine.closing.wait(timeout=0.05):
            try:
                self.wfile.write(b" ")
            except OSError:
                return

    def log_message(self, *args) -> None:
        pass


class Engine:
    """One running stand-in: where it listens, and the chat requests it was sent."""

    def __init__(
        self, answer: Callable[[dict], object], asks_for_key: bool = True
    ) -> None:
        self.answer = answer
        self.asks_for_key = asks_for_key
        self.seen: list[dict] = []
        self.closing = threading.Event()
        handler = type("Handler", (_Handler,), {"engine": self})
        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.root = f"http://127.0.0.1:{self._server.server_address[1]}"
        self.base = f"{self.root}/v1"
        threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        ).start()

    def close(self) -> None:
        self.closing.set()
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def start_engine() -> Iterator[Callable[..., Engine]]:
    """``start_engine(answer)`` starts a stand-in; every one is closed after the test."""
    engines: list[Engine] = []

    def start(
        answer: Callable[[dict], object] = good, *, asks_for_key: bool = True
    ) -> Engine:
        engines.append(Engine(answer, asks_for_key))
        return engines[-1]

    yield start
    for engine in engines:
        engine.close()


def _ignores_the_tool_result(body: dict) -> object:
    if body["messages"][-1]["role"] == "tool":
        return say("It is probably nice in Tokyo at this time of the year.")
    return good(body)


def _writes_the_call_as_text(body: dict) -> object:
    if "tools" in body:
        return say('<tool_call>{"name": "get_weather", "city": "Tokyo"}</tool_call>')
    return good(body)


def _only_reasons(body: dict) -> object:
    return say(None, reasoning_content="Let me think. " * 100)


def _only_reasons_about_tools(body: dict) -> object:
    return _only_reasons(body) if "tools" in body else good(body)


def _fails_one_in_parallel(body: dict) -> object:
    if "(request 3)" in body["messages"][-1]["content"]:
        return 500, "out of memory"
    return good(body)


def _miscounts(body: dict) -> object:
    return say("2 + 3 is 15.") if "tools" not in body else good(body)


def _refuses_tools(body: dict) -> object:
    return (400, "no tool-call parser") if "tools" in body else good(body)


def _repeats_the_key(body: dict) -> object:
    return 400, f"bad request with key {ENGINE_KEY}"


def _hangs(body: dict) -> object:
    return HANG


def _drips(body: dict) -> object:
    return DRIP


def _is_no_chat(body: dict) -> object:
    return 200, '{"choices": []}'


#: How an engine can be broken while its /health is fine.
BROKEN = {
    "ignores_the_tool_result": _ignores_the_tool_result,
    "writes_the_call_as_text": _writes_the_call_as_text,
    "only_reasons": _only_reasons,
    "only_reasons_about_tools": _only_reasons_about_tools,
    "fails_one_in_parallel": _fails_one_in_parallel,
    "miscounts": _miscounts,
    "refuses_tools": _refuses_tools,
    "repeats_the_key": _repeats_the_key,
    "hangs": _hangs,
    "drips": _drips,
    "is_no_chat": _is_no_chat,
}


@pytest.fixture
def broken() -> dict[str, Callable[[dict], object]]:
    """The broken engines by name, for ``start_engine``."""
    return BROKEN


@pytest.fixture
def engine_key_file(tmp_path):
    """A private file with the key the stand-ins ask for."""
    path = tmp_path / "stand-in.key"
    path.write_text(ENGINE_KEY + "\n")
    path.chmod(0o600)
    return path
