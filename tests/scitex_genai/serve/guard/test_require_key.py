"""The middleware that runs inside vLLM: loaded the way vLLM loads it, from its folder, by a fresh Python."""

from __future__ import annotations

import subprocess
import sys

import pytest

from scitex_genai.serve._engine_key import GUARD_DIR

KEY = "k" * 64
# One request through the middleware; prints the status the client would see (200 = it reached the engine).
PROBE = """
import asyncio, sys
from require_key import RequireKey

async def engine(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})

async def main(kind, method, path, *keys):
    seen = []
    async def send(message):
        seen.append(message.get("status", message.get("code")))
    headers = [(b"Authorization", key.encode()) for key in keys]
    scope = {"type": kind, "method": method, "path": path, "headers": headers}
    await RequireKey(engine)(scope, None, send)
    print([code for code in seen if code][0])

asyncio.run(main(*sys.argv[1:]))
"""


def _ask(*args: str, key: str = KEY) -> subprocess.CompletedProcess[str]:
    env = {"PYTHONPATH": str(GUARD_DIR), "VLLM_API_KEY": key}
    return subprocess.run(
        [sys.executable, "-c", PROBE, *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


@pytest.mark.parametrize(
    ("args", "status"),
    [
        (("http", "GET", "/health"), "200"),
        (("http", "POST", "/health"), "401"),
        (("http", "GET", "/v1/models"), "401"),
        (("http", "POST", "/invocations"), "401"),
        (("http", "POST", "/invocations", f"Bearer {KEY}"), "200"),
        (("http", "POST", "/invocations", "Bearer wrong"), "401"),
        (("http", "POST", "/invocations", KEY), "401"),
        (("http", "POST", "/invocations", f"Bearer {KEY}", "Bearer wrong"), "401"),
        (("websocket", "GET", "/v1/realtime"), "1008"),
    ],
    ids=[
        "health_is_open",
        "only_for_reading",
        "models",
        "invocations",
        "right_key",
        "wrong_key",
        "without_bearer",
        "two_keys",
        "websocket",
    ],
)
def test_every_route_but_the_health_check_asks_for_the_key(args, status) -> None:
    # Arrange
    request = args

    # Act
    answer = _ask(*request)

    # Assert
    assert answer.stdout.strip() == status


@pytest.mark.parametrize("key", ["", "short"], ids=["none", "short"])
def test_without_a_usable_key_nothing_is_served(key) -> None:
    # Arrange
    request = ("http", "GET", "/health")

    # Act
    answer = _ask(*request, key=key)

    # Assert
    assert "refusing to serve" in answer.stderr
