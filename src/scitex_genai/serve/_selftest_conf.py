"""What an engine's conf says about the self-test that decides whether the engine is announced.

    SELFTEST=1                  # 0: announce the engine without one
    SELFTEST_CONCURRENCY=4      # chats at once
    SELFTEST_TOOLS=1            # 0: this engine does not call tools; reported as "not tested"
    SELFTEST_TIMEOUT_S=600      # limit for one request, from start to end

The test itself is ``selftest/engine_selftest.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ._guarded import EngineRefusedError
from .selftest.engine_selftest import (
    CONCURRENCY,
    MAX_CONCURRENCY,
    MAX_TOKENS,
    TIMEOUT_S,
    TOOL_MAX_TOKENS,
)

SELFTEST_SETTINGS = (
    "SELFTEST",
    "SELFTEST_CONCURRENCY",
    "SELFTEST_TOOLS",
    "SELFTEST_TIMEOUT_S",
)
#: A day: more is a typing error, and "no limit" (inf) is not offered.
MAX_TIMEOUT_S = 86400.0


class EngineSelftestError(EngineRefusedError):
    """The engine answers /health but failed its self-test; everything has been stopped."""


@dataclass(frozen=True)
class SelftestConf:
    """The self-test of ONE engine; validated at construction."""

    enabled: bool = True
    concurrency: int = CONCURRENCY
    tools: bool = True
    timeout_s: float = TIMEOUT_S

    def __post_init__(self) -> None:
        if not 1 <= self.concurrency <= MAX_CONCURRENCY:
            raise ValueError(
                f"SELFTEST_CONCURRENCY must be within 1..{MAX_CONCURRENCY}, "
                f"got {self.concurrency}"
            )
        if not 0 < self.timeout_s <= MAX_TIMEOUT_S:
            raise ValueError(
                f"SELFTEST_TIMEOUT_S must be within (0, {MAX_TIMEOUT_S:g}], "
                f"got {self.timeout_s}"
            )

    def options(self, max_model_len: int) -> dict[str, object]:
        """The options of ``run_selftest``. An engine refuses a reply budget larger than its context."""
        room = max(1, max_model_len // 2)
        return {
            "concurrency": self.concurrency,
            "tools": self.tools,
            "timeout_s": self.timeout_s,
            "max_tokens": min(MAX_TOKENS, room),
            "tool_max_tokens": min(TOOL_MAX_TOKENS, room),
        }


def _on(name: str, value: str | None) -> bool:
    """On unless the conf says 0."""
    if value in (None, "", "1"):
        return True
    if value == "0":
        return False
    raise ValueError(f"{name} must be 0 or 1, got {value!r}")


def _number(name: str, value: str | None, kind: type, default: float) -> float:
    try:
        return kind(value) if value else default
    except ValueError:
        what = "a whole number" if kind is int else "a number"
        raise ValueError(f"{name} must be {what}, got {value!r}") from None


def selftest_conf(values: Mapping[str, str]) -> SelftestConf:
    """The self-test settings among the ``NAME=value`` pairs of a conf."""
    enabled, concurrency, tools, timeout_s = SELFTEST_SETTINGS
    return SelftestConf(
        enabled=_on(enabled, values.get(enabled)),
        concurrency=_number(concurrency, values.get(concurrency), int, CONCURRENCY),
        tools=_on(tools, values.get(tools)),
        timeout_s=_number(timeout_s, values.get(timeout_s), float, TIMEOUT_S),
    )
