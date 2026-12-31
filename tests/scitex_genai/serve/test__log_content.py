"""Which vLLM settings put users' words into the engine's log, and how a conf accepts one."""

from __future__ import annotations

import pytest

from scitex_genai.serve._log_content import content_in_log, refuse_content_in_log


@pytest.mark.parametrize(
    "args",
    [
        ("--enable-log-outputs",),
        ("--enable_log_outputs",),
        ("--speculative-config", "{}"),
        ("--speculative_config={}",),
        ("--speculative-config.method", "mtp"),
        ("-sc", "{}"),
        ("--spec-tokens", "2"),
        ("--log-level", "DEBUG"),
        ("--uvicorn-log-level=trace",),
    ],
)
def test_an_argument_that_logs_content_is_found(args) -> None:
    # Arrange
    env: dict[str, str] = {}

    # Act
    found = content_in_log(args, env)

    # Assert
    assert len(found) == 1


@pytest.mark.parametrize(
    "env",
    [
        {"VLLM_LOGGING_LEVEL": "debug"},
        {"VLLM_REQUEST_BODY_LOG_LEVEL": "INFO"},
        {"VLLM_DEBUG_LOG_API_SERVER_RESPONSE": "true"},
    ],
    ids=lambda env: next(iter(env)),
)
def test_a_variable_that_logs_content_is_found(env) -> None:
    # Arrange
    args: tuple[str, ...] = ()

    # Act
    found = content_in_log(args, env)

    # Assert
    assert len(found) == 1


def test_ordinary_settings_are_left_alone() -> None:
    # Arrange
    args = ("--enable-log-requests", "--log-level", "info", "--kv-cache-dtype", "fp8")

    # Act
    found = content_in_log(args, {"VLLM_LOGGING_LEVEL": "WARNING"})

    # Assert
    assert found == []


def test_the_refusal_names_the_setting_and_the_line_that_accepts_it() -> None:
    # Arrange
    args = ("--enable-log-outputs",)

    # Act
    # Assert
    with pytest.raises(
        ValueError, match=r"--enable-log-outputs .*ALLOW_CONTENT_IN_LOG=1 in m\.conf"
    ):
        refuse_content_in_log("m", args, {}, allowed=False)


def test_a_conf_that_accepts_it_is_not_refused() -> None:
    # Arrange
    args = ("--enable-log-outputs",)

    # Act
    outcome = refuse_content_in_log("m", args, {}, allowed=True)

    # Assert
    assert outcome is None
