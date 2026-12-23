"""Settings that make vLLM write what users ask, or what it answers, into its log.

With its default settings vLLM logs the parameters of a request, not its text. The settings below change that:
logging of replies, a debug or trace level, logging of request bodies or raw responses. Speculative decoding is on
the list because vLLM writes the scheduler's state after a failed step: prompts as their length, but guessed tokens
as they are.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

ALLOW = "ALLOW_CONTENT_IN_LOG"
_LEVEL_FLAGS = ("--log-level", "--uvicorn-log-level")
_LOUD = ("debug", "trace")
_CONTENT_FLAGS = (
    "--enable-log-outputs",
    "--speculative",
    "--spec-method",
    "--spec-model",
    "--spec-tokens",
)
_CONTENT_ENV = ("VLLM_REQUEST_BODY_LOG_LEVEL", "VLLM_DEBUG_LOG_API_SERVER_RESPONSE")


def content_in_log(args: Iterable[str], env: Mapping[str, str]) -> list[str]:
    """The settings among ``args`` and ``env`` that put content into the log, as the user wrote them."""
    tokens = list(args)
    found = []
    for token, following in zip(tokens, [*tokens[1:], ""], strict=False):
        name, given, value = token.partition("=")
        flag = name.lower().replace("_", "-")
        level = value if given else following
        if flag == "-sc" or flag.startswith(_CONTENT_FLAGS):
            found.append(name)
        elif flag in _LEVEL_FLAGS and level.lower() in _LOUD:
            found.append(f"{name} {level}")
    if env.get("VLLM_LOGGING_LEVEL", "").lower() in _LOUD:
        found.append(f"VLLM_LOGGING_LEVEL={env['VLLM_LOGGING_LEVEL']}")
    return found + [name for name in _CONTENT_ENV if env.get(name)]


def refuse_content_in_log(
    key: str, args: Iterable[str], env: Mapping[str, str], *, allowed: bool
) -> None:
    """Raise unless nothing is found or the conf allows it."""
    found = [] if allowed else content_in_log(args, env)
    if found:
        raise ValueError(
            f"{key}: {', '.join(found)} can write what users ask or what the model answers into the "
            f"engine's log. Remove it, or accept that with the line {ALLOW}=1 in {key}.conf"
        )
