"""Who may do what at an inference gateway, over real HTTP to a real loopback engine."""

from __future__ import annotations

import asyncio
import http.server
import threading
from contextlib import asynccontextmanager, contextmanager

import httpx
import pytest

pytest.importorskip("fastapi")

from scitex_genai.gateway._inference import InferenceBackend, InferenceUpstreamPool
from scitex_genai.gateway._server import create_app
from scitex_genai.gateway._settings import load_settings

KEY = {"authorization": "Bearer relay-secret"}
ADMIN = ["/admin/drain", "/admin/resume", "/admin/members/m/quiesce", "/admin/members/m/resume"]


class _Engine(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def do_POST(self):
        self.rfile.read(int(self.headers["content-length"]))
        self.do_GET()

    def log_message(self, *_args):
        pass


@contextmanager
def _engine(port=0):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), _Engine)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


@asynccontextmanager
async def _gateway(*ports, **options):
    pool = InferenceUpstreamPool.from_urls(
        [f"http://127.0.0.1:{p}" for p in ports], token_capacity_per_upstream=None
    )
    backend = InferenceBackend(pool)
    app = create_app(backend, api_key="relay-secret", **options)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client,
    ):
        yield client


async def _ask(client):
    body = {"model": "m", "messages": [{"role": "user", "content": "1+1?"}]}
    return (await client.post("/v1/chat/completions", json=body, headers=KEY)).status_code


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ADMIN)
async def test_without_admin_routes_the_key_cannot_steer_the_gateway(path):
    # Arrange
    with _engine() as port:
        async with _gateway(port, admin_routes=False) as client:
            # Act
            answer = await client.post(path, headers=KEY)
    # Assert
    assert answer.status_code == 404


@pytest.mark.asyncio
async def test_without_admin_routes_a_question_is_answered():
    # Arrange
    with _engine() as port:
        async with _gateway(port, admin_routes=False) as client:
            # Act
            status = await _ask(client)
    # Assert
    assert status == 200


@pytest.mark.asyncio
async def test_admin_routes_are_there_by_default():
    # Arrange
    with _engine() as port:
        async with _gateway(port) as client:
            # Act
            answer = await client.get("/admin/status", headers=KEY)
    # Assert
    assert answer.status_code == 200


@pytest.mark.asyncio
async def test_a_key_with_other_letters_is_refused():
    # Arrange
    with _engine() as port:
        async with _gateway(port) as client:
            # Act
            answer = await client.get("/v1/models", headers={"x-api-key": "schl\u00fcssel".encode("latin-1")})
    # Assert
    assert answer.status_code == 401


@pytest.mark.asyncio
async def test_the_list_of_routes_is_not_served():
    # Arrange
    with _engine() as port:
        async with _gateway(port) as client:
            # Act
            answer = await client.get("/openapi.json")
    # Assert
    assert answer.status_code == 404


@pytest.mark.asyncio
async def test_one_engine_is_asked_again_soon_after_it_is_back():
    # Arrange
    with _engine() as port:
        pass
    async with _gateway(port) as client:
        while_away = await _ask(client)
        with _engine(port):
            await asyncio.sleep(1.2)
            # Act
            back = await _ask(client)
    # Assert
    assert (while_away >= 500, back) == (True, 200)


@pytest.mark.asyncio
async def test_a_blocked_engine_that_stays_away_is_refused_quickly():
    # Arrange
    with _engine() as port:
        pass
    async with _gateway(port) as client:
        await _ask(client)
        await asyncio.sleep(1.2)
        # Act
        status = await asyncio.wait_for(_ask(client), timeout=5)
    # Assert
    assert status >= 500


@pytest.mark.asyncio
async def test_many_requests_after_a_gap_are_all_answered():
    # Arrange
    with _engine() as port:
        pass
    async with _gateway(port) as client:
        await _ask(client)
        with _engine(port):
            await asyncio.sleep(1.2)
            # Act
            answers = await asyncio.gather(*(_ask(client) for _ in range(8)))
    # Assert
    assert answers == [200] * 8


@pytest.mark.parametrize(("line", "expected"), [("", True), ("  admin_routes: false\n", False)])
def test_setting_is_read_from_the_file(tmp_path, line, expected):
    # Arrange
    path = tmp_path / "config.yaml"
    path.write_text("gateway:\n  port: 8765\n" + line)
    # Act
    settings = load_settings(path)
    # Assert
    assert settings.admin_routes is expected
