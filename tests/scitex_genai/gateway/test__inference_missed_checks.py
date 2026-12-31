"""One missed check does not close an engine that works; several in a row do."""

from __future__ import annotations

import asyncio
import http.server
import json
import threading
import time
from contextlib import asynccontextmanager, contextmanager

import httpx
import pytest
from _waits import MUST_HAPPEN_S, until

pytest.importorskip("fastapi")

from scitex_genai.gateway._inference import InferenceBackend, InferenceUpstreamPool
from scitex_genai.gateway._server import create_app


class _Engine(http.server.BaseHTTPRequestHandler):
    """Its state is on the server: how it answers a check, and when it answers a question."""

    def _answer(self, status):
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def do_GET(self):
        time.sleep(self.server.check_takes_s)
        self._answer(self.server.check_status)

    def do_POST(self):
        self.rfile.read(int(self.headers["content-length"]))
        self.server.asked.set()
        self.server.may_answer.wait(MUST_HAPPEN_S)
        self._answer(200)

    def log_message(self, *_args):
        pass

    def handle(self):
        try:
            super().handle()
        except ConnectionError:
            pass  # the gateway gave up waiting


@contextmanager
def _engine(check_status=200, check_takes_s=0.0):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Engine)
    server.check_status = check_status
    server.check_takes_s = check_takes_s
    server.asked = threading.Event()
    server.may_answer = threading.Event()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server
    finally:
        server.may_answer.set()
        server.shutdown()
        server.server_close()


@asynccontextmanager
async def _gateway(engine, **options):
    """A gateway in front of one engine: its client and the engine's place in the pool."""
    pool = InferenceUpstreamPool.from_urls(f"http://127.0.0.1:{engine.server_address[1]}")
    options = {"health_probe_timeout_s": MUST_HAPPEN_S, **options}
    app = create_app(InferenceBackend(pool, health_cache_ttl_s=0, **options), api_key="k")
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway", timeout=MUST_HAPPEN_S
        ) as client,
    ):
        yield client, pool.upstreams[0]


async def _health(client):
    return (await client.get("/health")).status_code


@pytest.mark.asyncio
async def test_one_missed_check_does_not_close_a_working_engine():
    # Arrange
    with _engine() as engine:
        async with _gateway(engine) as (client, _):
            before = await _health(client)
            engine.check_status = 503
            # Act
            missed = await _health(client)
            engine.check_status = 200
            after = await _health(client)
    # Assert
    assert (before, missed, after) == (200, 200, 200)


@pytest.mark.asyncio
async def test_one_missed_check_does_not_cut_off_a_running_question():
    # Arrange
    with _engine() as engine:
        async with _gateway(engine) as (client, _):
            await _health(client)
            question = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    content=json.dumps({"messages": [{"role": "user", "content": "q"}]}),
                    headers={"authorization": "Bearer k"},
                )
            )
            await until(engine.asked.is_set, "the question at the engine")
            engine.check_status = 503
            # Act
            await _health(client)
            engine.check_status = 200
            await asyncio.sleep(0.1)
            engine.may_answer.set()
            answer = await question
    # Assert
    assert answer.status_code == 200


@pytest.mark.asyncio
async def test_the_second_miss_in_a_row_closes_the_engine():
    # Arrange
    with _engine() as engine:
        async with _gateway(engine) as (client, _):
            await _health(client)
            engine.check_status = 503
            # Act
            seen = [await _health(client), await _health(client)]
    # Assert
    assert seen == [200, 503]


@pytest.mark.asyncio
async def test_a_missed_check_is_repeated_when_nobody_asks_for_health_again():
    # Arrange
    with _engine() as engine:
        async with _gateway(engine) as (client, member):
            await _health(client)
            engine.check_status = 503
            # Act
            await _health(client)
            await until(lambda: member.reachable is False, "the engine closed")
            closed_for = member.unreachable_reason
    # Assert
    assert closed_for == "http_status_503"


@pytest.mark.asyncio
async def test_misses_with_a_good_check_in_between_do_not_add_up():
    # Arrange
    with _engine() as engine:
        async with _gateway(engine) as (client, _):
            seen = [await _health(client)]
            # Act
            for status in (503, 200, 503, 200, 503):
                engine.check_status = status
                seen.append(await _health(client))
    # Assert
    assert seen == [200] * 6


@pytest.mark.asyncio
async def test_a_refused_connection_closes_the_engine_at_once():
    # Arrange
    with _engine() as engine:
        async with _gateway(engine) as (client, _):
            before = await _health(client)
            engine.shutdown()
            engine.server_close()
            # Act
            after = await client.get("/health")
    # Assert
    assert (before, after.status_code, after.json()["active_members"]) == (200, 503, 0)


@pytest.mark.asyncio
async def test_a_member_whose_connection_is_refused_is_not_ready():
    # Arrange: a rollout accepts a gateway only when every member is ready
    with _engine() as engine:
        async with _gateway(engine) as (client, _):
            await _health(client)
            engine.shutdown()
            engine.server_close()
            # Act
            after = await client.get("/health")
    # Assert
    assert [member["ready"] for member in after.json()["members"]] == [False]


@pytest.mark.asyncio
async def test_an_engine_that_never_answered_is_closed_at_its_first_miss():
    # Arrange: a new gateway with a wrong engine key must not call itself ready
    with _engine(check_status=401) as engine:
        async with _gateway(engine) as (client, _):
            # Act
            status = await _health(client)
    # Assert
    assert status == 503


@pytest.mark.asyncio
async def test_a_slow_engine_that_passes_the_longer_check_stays_ready():
    # Arrange
    with _engine(check_takes_s=0.6) as engine:
        async with _gateway(engine, health_probe_timeout_s=0.2) as (client, _):
            seen = []
            for _ in range(3):
                # Act
                seen.append(await _health(client))
                await asyncio.sleep(1.2)
    # Assert
    assert seen == [200] * 3


@pytest.mark.asyncio
async def test_an_engine_that_came_back_is_open_and_has_no_old_misses():
    # Arrange
    with _engine() as engine:
        async with _gateway(engine) as (client, member):
            await _health(client)
            engine.check_status = 503
            for _ in range(3):
                await _health(client)
            engine.check_status = 200
            # Act: it opens by itself, then misses one check
            await until(lambda: member.reachable is True, "the engine open again")
            engine.check_status = 503
            missed = await _health(client)
    # Assert
    assert missed == 200
