"""Agents that start with the same text are different callers: none waits for another.

A batch of agents is often started on one task text. The gateway recognises a conversation
without a session header by its first message, so all of them look like one conversation. That
guess may choose the upstream; it must not make them wait for each other.
"""

from __future__ import annotations

import asyncio
import http.server
import json
import threading
from collections.abc import AsyncIterator, Iterator

import pytest


from scitex_genai.gateway._inference import InferenceBackend, InferenceUpstreamPool

SAME_START = [
    {"role": "system", "content": "You are an agent."},
    {"role": "user", "content": "Solve the task in this folder."},
]


class MeetingUpstream:
    """An engine that answers only when ``expected`` requests are inside at the same time.

    It answers each request with the last message of that request, so an answer that went to
    the wrong caller is seen.
    """

    def __init__(self, expected: int, patience_s: float) -> None:
        self.inside = 0
        self.most = 0
        lock = threading.Lock()
        everybody = threading.Event()
        upstream = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                with lock:
                    upstream.inside += 1
                    upstream.most = max(upstream.most, upstream.inside)
                    if upstream.inside >= expected:
                        everybody.set()
                everybody.wait(timeout=patience_s)
                answer = body["messages"][-1]["content"].encode()
                with lock:
                    upstream.inside -= 1
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(answer)))
                self.end_headers()
                self.wfile.write(answer)

            def do_GET(self) -> None:
                self.send_response(404)
                self.send_header("content-length", "0")
                self.end_headers()

            def log_message(self, *args) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        ).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def meeting_factory() -> Iterator:
    made: list[MeetingUpstream] = []

    def factory(expected: int, patience_s: float = 10.0) -> MeetingUpstream:
        made.append(MeetingUpstream(expected, patience_s))
        return made[-1]

    yield factory
    for upstream in made:
        upstream.close()


async def _collect(body: AsyncIterator[bytes]) -> bytes:
    return b"".join([chunk async for chunk in body])


async def _ask(backend: InferenceBackend, own: str, headers: dict[str, str]) -> str:
    body = {
        "model": "local-model",
        "messages": [*SAME_START, {"role": "user", "content": own}],
    }
    reply = await backend.relay(
        "POST",
        "/v1/chat/completions",
        body=json.dumps(body).encode(),
        headers=headers,
    )
    return (await _collect(reply.body)).decode()


@pytest.mark.asyncio
async def test_agents_with_the_same_first_message_are_served_at_once(
    meeting_factory,
) -> None:
    # Arrange
    upstream = meeting_factory(expected=4)
    backend = InferenceBackend(InferenceUpstreamPool.from_urls(upstream.url))
    # Act
    await asyncio.gather(*(_ask(backend, f"agent {n}", {}) for n in range(4)))
    # Assert
    assert upstream.most == 4


@pytest.mark.asyncio
async def test_each_agent_with_the_same_first_message_gets_its_own_answer(
    meeting_factory,
) -> None:
    # Arrange
    upstream = meeting_factory(expected=4)
    backend = InferenceBackend(InferenceUpstreamPool.from_urls(upstream.url))
    # Act
    answers = await asyncio.gather(*(_ask(backend, f"agent {n}", {}) for n in range(4)))
    # Assert
    assert answers == [f"agent {n}" for n in range(4)]


@pytest.mark.asyncio
async def test_every_slot_is_free_after_agents_with_the_same_first_message(
    meeting_factory,
) -> None:
    # Arrange -- texts of one length: the slots differ in nothing but their owner
    upstream = meeting_factory(expected=4)
    backend = InferenceBackend(InferenceUpstreamPool.from_urls(upstream.url))
    # Act
    await asyncio.gather(*(_ask(backend, f"agent {n}", {}) for n in range(4)))
    state = backend.pool.status()[0]
    # Assert
    assert (state["in_flight"], state["queued"]) == (0, 0)


@pytest.mark.asyncio
async def test_a_named_session_is_still_served_one_request_at_a_time(
    meeting_factory,
) -> None:
    # Arrange -- short patience: the second request must not come while the first is inside
    upstream = meeting_factory(expected=2, patience_s=0.3)
    backend = InferenceBackend(InferenceUpstreamPool.from_urls(upstream.url))
    named = {"X-SciTeX-Session-ID": "one-agent"}
    # Act
    await asyncio.gather(*(_ask(backend, f"turn {n}", named) for n in range(2)))
    # Assert
    assert upstream.most == 1


@pytest.mark.asyncio
async def test_agents_with_the_same_first_message_still_share_an_upstream(
    meeting_factory,
) -> None:
    # Arrange -- the guess keeps its use: the common start is cached on one upstream
    first, second = meeting_factory(expected=1), meeting_factory(expected=1)
    backend = InferenceBackend(InferenceUpstreamPool.from_urls([first.url, second.url]))
    # Act
    for n in range(3):
        await _ask(backend, f"agent {n}", {})
    # Assert
    assert sorted((first.most, second.most)) == [0, 1]


@pytest.mark.asyncio
async def test_a_late_second_release_does_not_free_the_slot_of_another_agent() -> None:
    # Arrange -- same session guess, same length, two owners
    pool = InferenceUpstreamPool.from_urls("http://only:1")
    member = await pool.acquire("guess", input_tokens=10, owner="a")
    await pool.acquire("guess", input_tokens=10, owner="b")
    # Act
    await pool.release(member, input_tokens=10, session_id="a")
    await pool.release(member, input_tokens=10, session_id="a")
    # Assert
    assert pool.status()[0]["in_flight"] == 1
