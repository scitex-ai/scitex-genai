"""Gateway fixtures: a REAL HTTP upstream on an ephemeral loopback port.

Not a mock (PA-306). It is Python's ``http.server`` in a thread answering over
a socket, so the relay under test opens a real connection, sends real bytes,
and reads a real chunked reply — the same path a vLLM upstream exercises.
"""

from __future__ import annotations

import asyncio
import http.server
import os
import socket
import threading
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest
from _waits import HOLD_S, MUST_HAPPEN_S
from scitex_config import get_scitex_dir

from scitex_genai.gateway._secrets import GATEWAY_KEY_ENV


@pytest.fixture(autouse=True)
def isolate_the_scitex_store(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """No gateway test may read or write the developer's real ``~/.scitex``.

    ``install-unit`` LEGITIMATELY writes the gateway key to
    ``$SCITEX_DIR/genai/secrets``, so any test that drives the CLI writes a real
    key into a real home unless the store is redirected. Measured 2026-09-07:
    it did exactly that on the machine this was written on, before this fixture
    existed -- a 64-character key appeared in ``~/.scitex/genai/secrets`` as a
    side effect of running the suite.

    The key variable is cleared for the same reason it is cleared in
    ``test__secrets``: this fleet injects ``SCITEX_*`` names into agent
    containers, and a test that inherits one stops testing the logic and starts
    testing the ambient environment -- passing in CI where it is unset and
    behaving differently everywhere it is set.

    Autouse and in ``conftest`` on purpose: a future test that calls the CLI
    cannot forget to do this, which is the difference between a rule and a
    barrier.
    """
    previous = {name: os.environ.get(name) for name in ("SCITEX_DIR", GATEWAY_KEY_ENV)}
    os.environ["SCITEX_DIR"] = str(tmp_path_factory.mktemp("scitex"))
    # A present blank value keeps the developer's real ``$HOME/.env`` key out
    # (the dotenv layer applies only to an ABSENT name), while
    # resolve_gateway_key still treats it as unset after ``strip()``.
    get_scitex_dir()
    os.environ[GATEWAY_KEY_ENV] = " "
    yield
    for name, value in previous.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@pytest.fixture
def gateway_key_env():
    """Set the real key variable for one test.

    Restoring is ``isolate_the_scitex_store``'s job -- it snapshots and puts
    back whatever was there, so a test that sets a key cannot leak it into the
    next one.
    """
    return lambda value: os.environ.__setitem__(GATEWAY_KEY_ENV, value)


class RecordingUpstream:
    """Replays one scripted reply per request and records what it was asked."""

    def __init__(
        self,
        *,
        status: int = 200,
        content_type: str = "application/json",
        chunks: tuple[bytes, ...] = (b'{"ok": true}',),
        block_until: threading.Event | None = None,
        block_path: str | None = None,
        abort_releases: bool = False,
        abort_status: int = 200,
        block_before_first_chunk: threading.Event | None = None,
        block_after_first_chunk: threading.Event | None = None,
        engine_generation: str = "0123456789abcdef0123456789abcdef",
        required_key: str | None = None,
    ) -> None:
        self.status = status
        self.content_type = content_type
        self.chunks = chunks
        self.block_until = block_until
        self.block_path = block_path
        self.abort_releases = abort_releases
        self.abort_status = abort_status
        self.block_before_first_chunk = block_before_first_chunk
        self.block_after_first_chunk = block_after_first_chunk
        self.engine_generation = engine_generation
        #: Like an engine with a key: 401 on every path without ``Authorization: Bearer <key>``.
        self.required_key = required_key
        self.request_started = threading.Event()
        self.response_headers_sent = threading.Event()
        self.requests: list[dict[str, Any]] = []
        upstream = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _serve(self) -> None:
                length = int(self.headers.get("content-length") or 0)
                if upstream.required_key is not None and (
                    self.headers.get("authorization")
                    != f"Bearer {upstream.required_key}"
                ):
                    self.rfile.read(length)
                    self.send_response(401)
                    self.send_header("content-length", "0")
                    self.end_headers()
                    return
                if self.path == "/metrics":
                    generation = upstream.engine_generation
                    payload = (
                        f'sglang:num_running_reqs{{scitex_engine_generation="{generation}"}} 0\n'
                        f'sglang:num_queue_reqs{{scitex_engine_generation="{generation}"}} 0\n'
                        f'sglang:token_usage{{scitex_engine_generation="{generation}"}} 0\n'
                    ).encode()
                    self.send_response(200)
                    self.send_header("content-type", "text/plain")
                    self.send_header("content-length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    self.wfile.flush()
                    return
                upstream.requests.append(
                    {
                        "method": self.command,
                        "path": self.path,
                        "headers": {
                            name.lower(): value for name, value in self.headers.items()
                        },
                        "body": self.rfile.read(length) if length else b"",
                    }
                )
                upstream.request_started.set()
                if self.path == "/abort_request" and upstream.abort_releases:
                    release = upstream.block_until or upstream.block_before_first_chunk
                    assert release is not None
                    release.set()
                if upstream.block_until is not None and (
                    upstream.block_path is None or self.path == upstream.block_path
                ):
                    upstream.block_until.wait(timeout=HOLD_S)
                response_status = (
                    upstream.abort_status
                    if self.path == "/abort_request"
                    else upstream.status
                )
                self.send_response(response_status)
                self.send_header("content-type", upstream.content_type)
                self.send_header("transfer-encoding", "chunked")
                self.end_headers()
                upstream.response_headers_sent.set()
                if (
                    upstream.block_before_first_chunk is not None
                    and self.path != "/abort_request"
                ):
                    upstream.block_before_first_chunk.wait(timeout=HOLD_S)
                for index, chunk in enumerate(upstream.chunks):
                    self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                    self.wfile.flush()
                    if (
                        index == 0
                        and upstream.block_after_first_chunk is not None
                        and self.path != "/abort_request"
                    ):
                        upstream.block_after_first_chunk.wait(timeout=HOLD_S)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

            do_GET = _serve
            do_POST = _serve

            def log_message(self, *args: Any) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        # A short poll so ``shutdown()`` returns promptly at fixture teardown;
        # the default 0.5 s would add half a second per upstream to the suite.
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self.thread.start()
        # Wait until the server accepts connections: on a loaded CI runner
        # the thread may not have entered serve_forever yet when the first
        # probe fires, producing a connection timeout unrelated to the code.
        import socket as _socket
        import time as _time

        _deadline = _time.monotonic() + MUST_HAPPEN_S
        while True:
            try:
                with _socket.create_connection(
                    ("127.0.0.1", self.server.server_address[1]), timeout=0.2
                ):
                    break
            except OSError:
                if _time.monotonic() > _deadline:
                    raise
                _time.sleep(0.01)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture(autouse=True, scope="session")
def the_http_client_is_loaded() -> None:
    """Send one request before any test: httpx loads what it connects with only then, about a hundred modules.

    That took up to a second on a busy machine, inside whatever the first relay test of a process was timing.
    """
    upstream = RecordingUpstream()

    async def ask() -> None:
        async with httpx.AsyncClient(timeout=MUST_HAPPEN_S) as client:
            await client.get(upstream.url + "/metrics")

    asyncio.run(ask())
    upstream.close()


@pytest.fixture
def upstream_factory() -> Iterator[Callable[..., RecordingUpstream]]:
    created: list[RecordingUpstream] = []

    def factory(**kwargs: Any) -> RecordingUpstream:
        upstream = RecordingUpstream(**kwargs)
        created.append(upstream)
        return upstream

    yield factory
    for upstream in created:
        upstream.close()


@pytest.fixture
def dead_url_factory() -> Iterator[Callable[[], str]]:
    """Loopback URLs nothing listens on: a port bound, released, and left closed."""

    def factory() -> str:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return f"http://127.0.0.1:{sock.getsockname()[1]}"

    yield factory
