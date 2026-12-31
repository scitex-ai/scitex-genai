"""An endpoint reads its key when a request is sent: a key file rewritten in
place between two requests is what the second request carries.

The endpoint is a real loopback ``http.server`` (see tests/scitex_genai/conftest.py).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from scitex_genai import endpoints
from scitex_genai.endpoints import Endpoint, EndpointKeyError
from scitex_genai.llm import GenAI


def _rewrite_in_place(path: Path, text: str) -> None:
    """Same path, same inode, new content: how the window key is renewed."""
    with open(path, "r+", encoding="utf-8") as fh:
        fh.seek(0)
        fh.write(text)
        fh.truncate()


def test_a_key_file_rewritten_in_place_is_used_by_the_next_request(tsubame):
    # Arrange
    endpoint, key_file, seen = tsubame
    ai = GenAI(endpoint=endpoint)
    ai.complete("first")
    inode = key_file.stat().st_ino
    _rewrite_in_place(key_file, "key-window-2\n")

    # Act
    ai.complete("second")

    # Assert
    assert (
        key_file.stat().st_ino == inode,
        [r["authorization"] for r in seen],
    ) == (True, ["Bearer key-window-1", "Bearer key-window-2"])


def test_calling_the_instance_also_reads_the_key_again(tsubame):
    # Arrange
    endpoint, key_file, seen = tsubame
    ai = GenAI(endpoint=endpoint)
    ai.complete("first")
    _rewrite_in_place(key_file, "key-window-3")

    # Act
    ai("second")

    # Assert
    assert seen[-1]["authorization"] == "Bearer key-window-3"


def test_the_endpoint_model_is_what_the_request_names(tsubame):
    # Arrange
    endpoint, _, seen = tsubame

    # Act
    GenAI(endpoint=endpoint).complete("hi")

    # Assert
    assert seen[-1]["body"]["model"] == "qwen4-35b-a3b-fp8"


def test_an_unreadable_key_file_names_the_file_but_not_a_key(tmp_path):
    # Arrange
    endpoint = Endpoint(
        name="gone",
        base_url="http://127.0.0.1:9/v1",
        model="m",
        api_key_file=str(tmp_path / "missing.key"),
    )

    # Act
    read_key = endpoint.api_key

    # Assert
    with pytest.raises(EndpointKeyError, match=r"missing\.key is not readable"):
        read_key()


def test_an_env_key_is_read_when_the_request_is_sent():
    # Arrange
    name = "SCITEX_GENAI_TEST_ENDPOINT_API_KEY"
    endpoint = Endpoint(
        name="e", base_url="http://127.0.0.1:9/v1", model="m", api_key_env=name
    )
    os.environ[name] = "from-env"

    # Act
    try:
        key = endpoint.api_key()
    finally:
        os.environ.pop(name, None)

    # Assert
    assert key == "from-env"


def test_python_arguments_override_the_config(tsubame):
    # Arrange
    endpoint, _, _ = tsubame

    # Act
    changed = endpoints.get(endpoint, model="other-model", context_tokens=8192)

    # Assert
    assert (changed.model, changed.context_tokens, changed.base_url) == (
        "other-model",
        8192,
        endpoint.base_url,
    )


def test_the_history_budget_follows_the_context_size(tsubame):
    # Arrange
    endpoint, _, _ = tsubame

    # Act
    budget = endpoint.history_budget()

    # Assert
    assert budget == 262144 - 32768


def test_the_public_form_holds_where_the_key_is_not_the_key(tsubame):
    # Arrange
    endpoint, key_file, _ = tsubame

    # Act
    public = endpoint.as_dict()

    # Assert
    assert (public["api_key_file"], "key-window" in repr(public)) == (
        str(key_file),
        False,
    )


# EOF
