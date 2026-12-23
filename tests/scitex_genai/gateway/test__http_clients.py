"""The shared HTTP clients: what a request may never notice of the others, against real small engines."""

from __future__ import annotations

import asyncio
import gc
import http.server
import json
import os
import socket
import ssl
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from _waits import HOLD_S, MUST_HAPPEN_S, until

import scitex_genai
from scitex_genai.gateway._errors import UpstreamUnreachable
from scitex_genai.gateway._http_clients import HttpClients
from scitex_genai.gateway._inference import InferenceBackend, InferenceUpstreamPool
from scitex_genai.gateway._server import create_app

BODY = b'{"model":"m","messages":[]}'


class _Engine:
    """Keeps connections open like a real engine, sets a cookie, and can stop answering.

    After ``stop`` a connection that is still open is no use: it takes a request and ends without an answer.
    """

    def __init__(self, port: int = 0, hold: threading.Event | None = None) -> None:
        self.seen: list[tuple[str, dict[str, str]]] = []
        self.stopped = False
        engine = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def answer(self) -> None:
                self.rfile.read(int(self.headers.get("content-length") or 0))
                if engine.stopped:
                    self.close_connection = True
                    return
                if self.path != "/metrics":
                    headers = {k.lower(): v for k, v in self.headers.items()}
                    engine.seen.append((self.path, headers))
                    if hold is not None:
                        hold.wait(timeout=HOLD_S)
                self.send_response(302 if self.path == "/v1/messages" else 200)
                self.send_header("location", "/elsewhere")
                self.send_header("set-cookie", "who=me; path=/")
                self.send_header("content-length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            do_GET = do_POST = answer

            def log_message(self, *args) -> None:
                pass

        class Server(http.server.ThreadingHTTPServer):
            request_queue_size = 256

            def handle_error(self, request, client_address) -> None:
                pass  # a client that went away

        self._server = Server(("127.0.0.1", port), Handler)
        self.port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(
            target=self._server.serve_forever, args=(0.01,), daemon=True
        ).start()

    def stop(self) -> None:
        self.stopped = True
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def start_engine() -> Iterator[Callable[..., _Engine]]:
    engines: list[_Engine] = []

    def start(**options) -> _Engine:
        engines.append(_Engine(**options))
        return engines[-1]

    yield start
    for engine in engines:
        engine.stop()


async def _relay(backend: InferenceBackend, path: str = "/v1/chat/completions") -> int:
    reply = await backend.relay("POST", path, body=BODY, headers={})
    async for _ in reply.body:
        pass
    return reply.status_code


def test_one_client_for_each_kind_of_address() -> None:
    # Arrange
    clients = HttpClients()

    # Act
    first, second, tls = map(
        clients.client_for, ("http://a:1", "http://b:2/v1", "HTTPS://c:3")
    )

    # Assert
    assert (first is second, first is tls) == (True, False)


def test_the_plain_client_reads_no_certificates_and_would_refuse_every_one() -> None:
    # Arrange
    context = HttpClients().client_for("http://a:1")._transport._pool._ssl_context

    # Act
    checks = (context.get_ca_certs(), context.verify_mode, context.check_hostname)

    # Assert
    assert checks == ([], ssl.CERT_REQUIRED, True)


@pytest.mark.asyncio
async def test_an_engine_that_restarted_on_its_port_gets_the_next_request(
    start_engine,
) -> None:
    # Arrange
    old = start_engine()
    backend = InferenceBackend(InferenceUpstreamPool.from_urls(old.url))
    before = await _relay(backend)
    old.stop()
    new = start_engine(port=old.port)

    # Act
    after = await _relay(backend)

    # Assert
    assert (before, after, len(old.seen), len(new.seen)) == (200, 200, 1, 1)


@pytest.mark.asyncio
async def test_a_connection_is_not_used_a_second_time(start_engine) -> None:
    # Arrange: in a relay the metrics probe comes first and would hide a dead connection from the request.
    engine = start_engine()
    client = HttpClients().client_for(engine.url)
    before = await client.get(engine.url, timeout=MUST_HAPPEN_S)
    engine.stop()
    start_engine(port=engine.port)

    # Act
    after = await client.get(engine.url, timeout=MUST_HAPPEN_S)

    # Assert
    assert (before.status_code, after.status_code) == (200, 200)


@pytest.mark.asyncio
async def test_no_key_and_no_cookie_goes_from_one_engine_to_another(
    start_engine, tmp_path
) -> None:
    # Arrange
    key_file = tmp_path / "a.key"
    key_file.write_text("k" * 40)
    first, second = start_engine(), start_engine()
    pool = InferenceUpstreamPool.from_specs(
        [
            SimpleNamespace(
                label="a",
                url=first.url,
                token_capacity=None,
                api_key_file=str(key_file),
            ),
            SimpleNamespace(
                label="b", url=second.url, token_capacity=None, api_key_file=""
            ),
        ]
    )
    backend = InferenceBackend(pool)

    # Act
    for _ in range(4):
        await _relay(backend)
    sent = {
        name: {
            (headers.get("authorization"), headers.get("cookie"))
            for _, headers in engine.seen
        }
        for name, engine in (("a", first), ("b", second))
    }

    # Assert
    assert sent == {"a": {(f"Bearer {'k' * 40}", None)}, "b": {(None, None)}}


@pytest.mark.asyncio
async def test_a_redirect_is_passed_on_and_not_followed(start_engine) -> None:
    # Arrange
    engine = start_engine()
    backend = InferenceBackend(InferenceUpstreamPool.from_urls(engine.url))

    # Act
    status = await _relay(backend, "/v1/messages")

    # Assert
    assert (status, [path for path, _ in engine.seen]) == (302, ["/v1/messages"])


@pytest.fixture
def http_proxy() -> Iterator[Callable[[str], None]]:
    """Sets the proxy of this process and restores what was there."""
    names = ("http_proxy", "HTTP_PROXY", "no_proxy", "NO_PROXY")
    before = {name: os.environ.pop(name, None) for name in names}

    def use(url: str) -> None:
        os.environ["http_proxy"] = url

    yield use
    for name, value in before.items():
        os.environ.pop(name, None)
        if value is not None:
            os.environ[name] = value


@pytest.mark.asyncio
async def test_a_proxy_of_the_environment_is_used(start_engine, http_proxy) -> None:
    # Arrange
    proxy = start_engine()
    http_proxy(proxy.url)
    backend = InferenceBackend(InferenceUpstreamPool.from_urls("http://engine.test:1"))

    # Act
    status = await _relay(backend)
    asked = [path for path, _ in proxy.seen if path.endswith("/v1/chat/completions")]

    # Assert
    assert (status, asked) == (200, ["http://engine.test:1/v1/chat/completions"])


@pytest.mark.asyncio
async def test_more_requests_run_at_once_than_a_client_allows_by_itself(
    start_engine,
) -> None:
    # Arrange
    release = threading.Event()
    engine = start_engine(hold=release)
    pool = InferenceUpstreamPool.from_urls(engine.url, capacity_per_upstream=130)
    backend = InferenceBackend(pool, health_probe_timeout_s=MUST_HAPPEN_S)

    # Act
    tasks = [asyncio.create_task(_relay(backend)) for _ in range(130)]
    try:
        await until(lambda: len(engine.seen) == 130, "130 requests at the engine")
    finally:
        release.set()
    statuses = await asyncio.gather(*tasks)

    # Assert
    assert set(statuses) == {200}


@pytest.mark.parametrize("limit", [0.2, 900.0])
def test_a_request_carries_the_limit_it_was_given(limit) -> None:
    # Arrange
    exchange = HttpClients().exchange("http://a:1", limit)

    # Act
    request = exchange.build_request("POST", "http://a:1/v1/messages")

    # Assert
    assert set(request.extensions["timeout"].values()) == {limit}


@pytest.mark.asyncio
async def test_each_request_has_the_time_limit_of_its_own_backend(start_engine) -> None:
    # Arrange
    release = threading.Event()
    engine = start_engine(hold=release)
    backend = InferenceBackend(
        InferenceUpstreamPool.from_urls(engine.url), timeout_s=0.2
    )

    # Act
    # Assert
    with pytest.raises(UpstreamUnreachable, match="ReadTimeout"):
        await asyncio.wait_for(_relay(backend), MUST_HAPPEN_S)
    release.set()


@pytest.mark.asyncio
async def test_ending_one_request_leaves_the_others_running(start_engine) -> None:
    # Arrange
    release = threading.Event()
    engine = start_engine(hold=release)
    clients = HttpClients()

    async def ask(exchange) -> int:
        request = exchange.build_request("GET", engine.url + "/x")
        response = await exchange.send(request, stream=True)
        await response.aread()
        return response.status_code

    exchanges = [clients.exchange(engine.url, MUST_HAPPEN_S) for _ in range(2)]
    ended, kept = (asyncio.create_task(ask(exchange)) for exchange in exchanges)
    await until(lambda: len(engine.seen) == 2, "both requests at the engine")

    # Act
    ended.cancel()
    await asyncio.gather(ended, return_exceptions=True)
    await exchanges[0].aclose()
    release.set()

    # Assert
    assert await asyncio.wait_for(kept, MUST_HAPPEN_S) == 200


@pytest.mark.asyncio
async def test_the_gateway_opens_the_client_at_the_start_and_closes_it_at_the_end(
    start_engine,
) -> None:
    # Arrange
    backend = InferenceBackend(InferenceUpstreamPool.from_urls(start_engine().url))
    app = create_app(backend, api_key="secret")

    # Act
    async with app.router.lifespan_context(app):
        opened = dict(backend.http._clients)
    closed = [client.is_closed for client in opened.values()]

    # Assert
    assert (list(opened), closed) == (["http"], [True])


def test_after_the_start_the_first_request_loads_nothing_more() -> None:
    # Arrange
    code = """
import asyncio, sys
from scitex_genai.gateway._http_clients import HttpClients

async def answer(reader, writer):
    writer.write(b"HTTP/1.1 200 OK\\r\\ncontent-length: 2\\r\\n\\r\\n{}")

async def main():
    server = await asyncio.start_server(answer, "127.0.0.1", 0)
    url = "http://127.0.0.1:%d" % server.sockets[0].getsockname()[1]
    clients = HttpClients()
    await clients.open([url])
    before = set(sys.modules)
    await clients.client_for(url).get(url, timeout=30)
    print(sorted(set(sys.modules) - before))

asyncio.run(main())
"""
    source = str(Path(scitex_genai.__file__).parents[1])

    # Act
    done = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": source},
        capture_output=True,
        text=True,
        timeout=4 * MUST_HAPPEN_S,
        check=False,
    )

    # Assert
    assert done.stdout.strip() == "[]", done.stderr


@pytest.mark.asyncio
async def test_a_client_that_leaves_during_the_metrics_probe_leaves_nothing_behind() -> (
    None
):
    # Arrange: an engine that takes connections and never answers, then one that is gone.
    silent = socket.create_server(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{silent.getsockname()[1]}"
    backend = InferenceBackend(
        InferenceUpstreamPool.from_urls(url), health_probe_timeout_s=0.2
    )
    unseen: list[str] = []
    asyncio.get_running_loop().set_exception_handler(
        lambda loop, context: unseen.append(context["message"])
    )

    async def leave() -> None:
        """Keeps no reference: Python reports an unseen error when the task is collected."""
        leaving = asyncio.create_task(_relay(backend))
        await until(lambda: bool(backend._scheduler_probe_tasks), "the metrics probe")
        leaving.cancel()
        await asyncio.gather(leaving, return_exceptions=True)

    # Act
    await leave()
    await until(lambda: not backend._scheduler_probe_tasks, "the end of the probe")
    gc.collect()
    await asyncio.sleep(0)
    silent.close()

    # Assert
    assert unseen == []


@pytest.mark.asyncio
async def test_a_reply_is_still_read_when_admission_closes(start_engine) -> None:
    # Arrange: at SIGTERM the server closes admission first and lets admitted requests end.
    release = threading.Event()
    engine = start_engine(hold=release)
    backend = InferenceBackend(InferenceUpstreamPool.from_urls(engine.url))
    admitted = asyncio.create_task(_relay(backend))
    await until(lambda: len(engine.seen) == 1, "the request at the engine")

    # Act
    await backend.close()
    release.set()
    status = await asyncio.wait_for(admitted, MUST_HAPPEN_S)
    await backend.close_http()

    # Assert
    assert (status, json.loads(BODY)["model"]) == (200, "m")


class _Listening:
    """An engine that has a request and sends no headers; it sees when the connection of a request closes."""

    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []
        self.release = asyncio.Event()

    async def start(self) -> str:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        return f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}"

    async def _serve(self, reader, writer) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
        length = head.partition("content-length: ")[2].split("\r\n")[0]
        body = json.loads(await reader.readexactly(int(length or 0)) or "{}")
        name = body.get("input", "")
        if name in ("leaves", "stays"):
            self.events.append((name, "arrived"))
            closed = asyncio.create_task(reader.read())
            released = asyncio.create_task(self.release.wait())
            await asyncio.wait({closed, released}, return_when="FIRST_COMPLETED")
            released.cancel()
            if closed.done():
                self.events.append((name, "closed"))
                writer.close()
                return
            closed.cancel()
        writer.write(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}")
        await writer.drain()
        writer.close()


class _TwoWaiting:
    """Two requests on one shared client, both at an engine that has not sent any headers yet."""

    def __init__(self) -> None:
        self.engine = _Listening()
        self.user_left = asyncio.Event()

    async def start(self) -> _TwoWaiting:
        url = await self.engine.start()
        self.pool = InferenceUpstreamPool.from_urls(url, capacity_per_upstream=4)
        self.backend = InferenceBackend(self.pool, continuation_qos_enabled=True)
        await self.ask("known")
        self.leaves = asyncio.create_task(self.ask("leaves"))
        await until(lambda: ("leaves", "arrived") in self.engine.events, "the first")
        # Straight on the shared client: no rule of the gateway ends this one.
        client = self.backend.http.client_for(url)
        self.stays = asyncio.create_task(
            client.post(url, json={"input": "stays"}, timeout=MUST_HAPPEN_S)
        )
        await until(lambda: ("stays", "arrived") in self.engine.events, "the second")
        return self

    async def ask(self, name: str) -> None:
        async def client_disconnected() -> bool:
            return name == "leaves" and self.user_left.is_set()

        reply = await self.backend.relay(
            "POST",
            "/v1/responses",
            body=json.dumps({"model": "m", "input": name}).encode(),
            headers={"x-scitex-session-id": name},
            client_disconnected=client_disconnected,
        )
        async for _ in reply.body:
            pass

    async def outcome(self) -> tuple[list[str], int]:
        """Whose connection the engine saw close, and the status the other request got after that."""
        closed = ("leaves", "closed")
        await until(lambda: closed in self.engine.events, "the close at the engine")
        seen = [name for name, event in self.engine.events if event == "closed"]
        self.engine.release.set()
        status = (await self.stays).status_code
        await asyncio.gather(self.leaves, return_exceptions=True)
        return seen, status


@pytest.mark.asyncio
async def test_the_engine_sees_a_cancelled_request_close_and_no_other() -> None:
    # Arrange
    two = await _TwoWaiting().start()

    # Act
    two.leaves.cancel()
    outcome = await two.outcome()

    # Assert
    assert outcome == (["leaves"], 200)


@pytest.mark.asyncio
async def test_the_engine_sees_the_request_of_a_user_who_left_close_and_no_other() -> (
    None
):
    # Arrange
    two = await _TwoWaiting().start()

    # Act
    two.user_left.set()
    outcome = await two.outcome()

    # Assert
    assert outcome == (["leaves"], 200)


@pytest.mark.asyncio
async def test_an_engine_marked_unreachable_sees_the_relayed_request_close() -> None:
    # Arrange
    two = await _TwoWaiting().start()

    # Act
    await two.pool.mark_unreachable(two.pool.upstreams[0], reason="connection_refused")
    outcome = await two.outcome()

    # Assert
    assert outcome == (["leaves"], 200)


@pytest.mark.asyncio
async def test_the_engine_sees_a_request_that_made_way_close_and_no_other() -> None:
    # Arrange
    two = await _TwoWaiting().start()

    # Act: a known conversation takes the place of the new one, which starts again.
    await asyncio.wait_for(two.ask("known"), MUST_HAPPEN_S)
    outcome = await two.outcome()

    # Assert
    assert outcome == (["leaves"], 200)
