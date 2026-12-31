"""A caller that hangs up must not keep a place or its conversation. Real uvicorn, real sockets.

An in-process client does not show this: only a real server leaves the answer's generator behind when the
connection goes away. Garbage collection is off in these tests, so that nothing is freed by luck.
"""

from __future__ import annotations

import gc
import http.server
import json
import socket
import threading
import time
import urllib.request
from contextlib import contextmanager

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from scitex_genai.gateway._inference import (
    InferenceBackend,
    InferenceUpstreamPool,
    ResponseTokenReport,
)
from scitex_genai.gateway._server import _build_uvicorn_server, create_app

BODY = json.dumps(
    {"model": "m", "stream": True, "messages": [{"role": "user", "content": "a long story"}]}
).encode()
REQUEST = (
    b"POST /v1/chat/completions HTTP/1.1\r\nhost: gateway\r\nauthorization: Bearer k\r\n"
    b"content-type: application/json\r\ncontent-length: %d\r\n\r\n%s" % (len(BODY), BODY)
)


class _Engine(http.server.BaseHTTPRequestHandler):
    """Streams numbered pieces, then [DONE], then ends the body a moment later."""

    protocol_version = "HTTP/1.1"
    pieces = 5
    pause = 0.02  # s between two pieces

    def do_GET(self):
        self.send_response(200)
        self.send_header("content-length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def do_POST(self):
        self.rfile.read(int(self.headers["content-length"]))
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()
        try:
            for n in range(self.pieces):
                self._piece(b'data: {"n":%d}\n\n' % n)
                time.sleep(self.pause)
            self._piece(b"data: [DONE]\n\n")
            time.sleep(0.05)
            self.wfile.write(b"0\r\n\r\n")
        except OSError:
            self.server.hung_up.set()

    def _piece(self, data):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def log_message(self, *_args):
        pass


@contextmanager
def _gateway(pieces, pause=0.02):
    """A served gateway in front of one engine: its port, its pool, and the engine."""
    engine = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), type("Engine", (_Engine,), {"pieces": pieces, "pause": pause})
    )
    engine.hung_up = threading.Event()
    threading.Thread(target=engine.serve_forever, daemon=True).start()
    pool = InferenceUpstreamPool.from_urls(
        [f"http://127.0.0.1:{engine.server_address[1]}"], token_capacity_per_upstream=None
    )
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = _build_uvicorn_server(
        create_app(InferenceBackend(pool), api_key="k"), host="127.0.0.1", port=port, log_level="error"
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    gc.disable()
    try:
        yield port, pool, engine
    finally:
        gc.enable()
        server.should_exit = True
        thread.join(timeout=10)
        engine.shutdown()
        engine.server_close()


def _ask(port, until, limit=5.0):
    """Ask, read up to ``until``, hang up at once. Did it come within the limit?"""
    with socket.create_connection(("127.0.0.1", port)) as connection:
        connection.settimeout(limit)
        connection.sendall(REQUEST)
        got = b""
        try:
            while until not in got:
                piece = connection.recv(65536)
                if not piece:
                    return False
                got += piece
        except TimeoutError:
            return False
    return True


def _settled(pool, limit=5.0):
    """Places still taken when nothing should run any more."""
    end = time.monotonic() + limit
    while time.monotonic() < end and any(member.in_flight for member in pool.upstreams):
        time.sleep(0.05)
    return sum(member.in_flight for member in pool.upstreams)


def test_conversation_goes_on_after_a_caller_that_hangs_up_at_done():
    # Arrange
    with _gateway(pieces=5) as (port, _, _):
        # Act
        answered = [_ask(port, b"[DONE]") for _ in range(8)]
    # Assert
    assert answered == [True] * 8


def test_no_place_is_kept_after_a_caller_that_hangs_up_at_done():
    # Arrange
    with _gateway(pieces=5) as (port, pool, _):
        for _ in range(3):
            _ask(port, b"[DONE]")
        # Act
        taken = _settled(pool)
    # Assert
    assert taken == 0


def test_conversation_goes_on_at_once_after_a_stop_in_the_middle():
    # Arrange
    with _gateway(pieces=400) as (port, _, _):  # 8 s if nobody stops it
        _ask(port, b'"n":3')
        # Act
        answered = _ask(port, b'"n":3', limit=3.0)
    # Assert
    assert answered


def test_engine_is_told_that_the_caller_stopped():
    # Arrange
    with _gateway(pieces=400) as (port, _, engine):
        # Act
        _ask(port, b'"n":3')
        told = engine.hung_up.wait(timeout=3.0)
    # Assert
    assert told


def test_no_place_is_kept_when_the_engine_is_silent_while_the_caller_leaves():
    # Arrange
    with _gateway(pieces=3, pause=4.0) as (port, pool, _):
        _ask(port, b'"n":0')
        # Act
        taken = _settled(pool, limit=2.0)
    # Assert
    assert taken == 0


def _endings(port, limit=5.0):
    """How the gateway counted the requests, once it has counted one."""
    end = time.monotonic() + limit
    while True:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=limit) as answer:
            ended = json.load(answer)["request_lifecycle"]["terminal_total"]
        if ended or time.monotonic() > end:
            return ended
        time.sleep(0.05)


def test_a_caller_that_hangs_up_at_done_counts_as_completed():
    # Arrange
    with _gateway(pieces=5) as (port, _, _):
        _ask(port, b"[DONE]")
        # Act
        ended = _endings(port)
    # Assert
    assert ended == {"completed": 1}


def test_a_caller_that_stops_in_the_middle_counts_as_disconnected():
    # Arrange
    with _gateway(pieces=400) as (port, _, _):
        _ask(port, b'"n":3')
        # Act
        ended = _endings(port)
    # Assert
    assert ended == {"disconnected": 1}


@pytest.mark.parametrize(
    "last",
    [
        b"data: [DONE]\n\n",
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
        b'event: response.completed\ndata: {"type":"response.completed","response":{}}\n\n',
    ],
    ids=["chat", "messages", "responses"],
)
def test_the_last_event_of_each_protocol_ends_the_answer(last):
    # Arrange
    report = ResponseTokenReport()
    report.feed(b'data: {"type":"other"}\n\n')
    before = report.ended
    # Act
    report.feed(last)
    # Assert
    assert (before, report.ended) == (False, True)
