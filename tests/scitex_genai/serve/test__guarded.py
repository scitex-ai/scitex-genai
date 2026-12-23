"""The check of a fresh engine, against real local HTTP servers."""

from __future__ import annotations

import http.server
import threading
from collections.abc import Callable, Iterator

import pytest

from scitex_genai.serve._guarded import (
    CLOSED_TO_ALL,
    OPEN,
    SILENT,
    UNSETTLED,
    ask_sidecar,
    http_status,
    what_is_wrong,
)

KEY = "k" * 64


@pytest.fixture
def engine() -> Iterator[Callable[..., str]]:
    """Start a server that asks for ``key`` on every path but those in ``open_paths``; returns its URL."""
    servers: list[http.server.ThreadingHTTPServer] = []

    def start(
        *, key: str = KEY, open_paths: tuple[str, ...] = (), busy: int = 0
    ) -> str:
        left = {"busy": busy}

        class Handler(http.server.BaseHTTPRequestHandler):
            def _answer(self) -> None:
                self.rfile.read(int(self.headers.get("content-length") or 0))
                known = self.headers.get("authorization") == f"Bearer {key}"
                status = 200 if known or self.path in open_paths else 401
                if left["busy"] > 0:
                    left["busy"] -= 1
                    status = 503
                self.send_response(status)
                self.send_header("content-length", "0")
                self.end_headers()

            do_GET = _answer
            do_POST = _answer

            def log_message(self, *args) -> None:
                """Quiet."""

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def _check(url: str) -> str:
    return what_is_wrong(url, KEY, sleep=lambda seconds: None)


def test_an_engine_that_asks_for_its_key_is_fine(engine) -> None:
    # Arrange
    url = engine()

    # Act
    problem = _check(url)

    # Assert
    assert problem == ""


@pytest.mark.parametrize(
    "path", ["/v1/models", "/tokenize", "/invocations", "/generate"]
)
def test_one_open_route_is_enough_to_refuse_the_engine(engine, path) -> None:
    # Arrange
    url = engine(open_paths=(path,))

    # Act
    problem = _check(url)

    # Assert
    assert f"{path} without a key gave 200" in problem


def test_an_engine_that_does_not_know_the_key_is_refused(engine) -> None:
    # Arrange
    url = engine(key="another" * 8)

    # Act
    problem = _check(url)

    # Assert
    assert problem == "GET /v1/models with the key gave 401, expected 200"


def test_an_engine_that_is_still_settling_is_asked_again(engine) -> None:
    # Arrange
    url = engine(busy=2)

    # Act
    problem = _check(url)

    # Assert
    assert problem == ""


def test_an_engine_that_never_answers_is_refused() -> None:
    # Arrange
    def silent(method: str, url: str, key: str | None) -> int:
        return 0

    # Act
    problem = what_is_wrong("http://engine", KEY, sleep=lambda s: None, status=silent)

    # Assert
    assert problem == "GET /v1/models without a key gave no answer, expected 401"


def test_a_server_that_is_not_there_gives_no_status(engine) -> None:
    # Arrange
    url = "http://127.0.0.1:9"

    # Act
    status = http_status("GET", url + "/v1/models", None, timeout_s=1.0)

    # Assert
    assert status == 0


def test_a_sidecar_that_refuses_is_closed(engine) -> None:
    # Arrange
    url = engine()

    # Act
    state, _ = ask_sidecar(url)

    # Assert
    assert state == CLOSED_TO_ALL


@pytest.mark.parametrize("path", ["/v1/models", "/v1/chat/completions"])
def test_one_open_route_makes_a_sidecar_open(engine, path) -> None:
    # Arrange
    url = engine(open_paths=(path,))

    # Act
    state, said = ask_sidecar(url)

    # Assert
    assert (state, f"{path} without a key gave 200" in said) == (OPEN, True)


def test_a_sidecar_that_gives_a_5xx_has_not_settled(engine) -> None:
    # Arrange
    url = engine(busy=1)

    # Act
    state, _ = ask_sidecar(url)

    # Assert
    assert state == UNSETTLED


def test_a_sidecar_that_is_not_up_is_silent() -> None:
    # Arrange
    url = "http://127.0.0.1:9"

    # Act
    state, _ = ask_sidecar(url)

    # Assert
    assert state == SILENT


def test_a_missing_route_does_not_count_as_a_refusal_of_a_sidecar() -> None:
    # Arrange
    def not_found(method: str, url: str, key: str | None) -> int:
        return 404

    # Act
    state, _ = ask_sidecar("http://sidecar", not_found)

    # Assert
    assert state == OPEN
