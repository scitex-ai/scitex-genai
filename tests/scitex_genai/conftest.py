"""Shared fixtures: a real OpenAI-compatible endpoint on a loopback port.

The server records what it was sent (no mocks): each request's Authorization
header and JSON body. It answers every chat completion with ``page text`` and a
fixed token usage (``USAGE``).
"""

from __future__ import annotations

import http.server
import json
import os
import threading
from pathlib import Path
from typing import Iterator

import pytest

USAGE = {"prompt_tokens": 1234, "completion_tokens": 56}


class _Recorder(http.server.BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self) -> None:  # noqa: N802 (http.server API)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append(
            {"authorization": self.headers.get("Authorization"), "body": body}
        )
        payload = json.dumps(
            {
                "id": "cmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "page text"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    **USAGE,
                    "total_tokens": USAGE["prompt_tokens"] + USAGE["completion_tokens"],
                },
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def openai_compatible_server() -> Iterator[tuple[str, list]]:
    """A loopback OpenAI-compatible endpoint; yields (base_url, requests seen)."""
    handler = type("Recorder", (_Recorder,), {"seen": []})
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1", handler.seen
    httpd.shutdown()
    httpd.server_close()


def write_endpoints_config(path: Path, base_url: str, key_file: Path) -> Path:
    """A ``config.yaml`` defining the ``tsubame`` endpoint."""
    path.write_text(
        "endpoints:\n"
        "  tsubame:\n"
        "    label: Qwen · TSUBAME\n"
        f"    base_url: {base_url}\n"
        "    model: qwen4-35b-a3b-fp8\n"
        f"    api_key_file: {key_file}\n"
        "    context_tokens: 262144\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def tsubame(tmp_path, openai_compatible_server):
    """(Endpoint, its key file, requests seen) for a ``tsubame`` entry on the server."""
    from scitex_genai import endpoints

    base_url, seen = openai_compatible_server
    key_file = tmp_path / "tsubame-serve.key"
    key_file.write_text("key-window-1\n", encoding="utf-8")
    config = write_endpoints_config(tmp_path / "config.yaml", base_url, key_file)
    return endpoints.get("tsubame", paths=[config]), key_file, seen


def message_of(call, error) -> str:
    """The message of the *error* that *call* raises ("" if it raises none)."""
    try:
        call()
    except error as exc:
        return str(exc)
    return ""


class ScitexScope:
    """SCITEX_DIR and cwd pointed at tmp dirs inside the block (restored after)."""

    def __init__(self, root: Path) -> None:
        self.user = root / "home-scitex"
        self.project = root / "project"
        (self.user / "genai").mkdir(parents=True)
        (self.project / ".git").mkdir(parents=True)
        (self.project / ".scitex" / "genai").mkdir(parents=True)

    def __enter__(self):
        self._saved = (os.environ.get("SCITEX_DIR"), os.getcwd())
        os.environ["SCITEX_DIR"] = str(self.user)
        os.chdir(self.project)
        return self

    def __exit__(self, *exc) -> None:
        saved_dir, saved_cwd = self._saved
        os.chdir(saved_cwd)
        if saved_dir is None:
            os.environ.pop("SCITEX_DIR", None)
        else:
            os.environ["SCITEX_DIR"] = saved_dir


@pytest.fixture
def server_usage() -> dict:
    """The token usage the loopback endpoint reports for every request."""
    return dict(USAGE)


@pytest.fixture
def endpoints_config():
    """``write_endpoints_config(path, base_url, key_file)``."""
    return write_endpoints_config


@pytest.fixture
def raised_message():
    """``message_of(call, error)``."""
    return message_of


@pytest.fixture
def scitex_scope(tmp_path) -> ScitexScope:
    """A user scope and a git project scope under tmp_path (enter to use)."""
    return ScitexScope(tmp_path)


# EOF
