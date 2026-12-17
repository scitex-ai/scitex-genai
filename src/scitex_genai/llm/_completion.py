"""The result of one non-streaming request: the text and the tokens it used."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Usage:
    """Tokens one request used, as the endpoint reported them (0: not reported)."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def as_dict(self) -> dict:
        return {**asdict(self), "total_tokens": self.total_tokens}


@dataclass(frozen=True)
class Completion:
    """What ``GenAI(...).complete(...)`` returns."""

    text: str
    usage: Usage
    model: str = ""

    def __str__(self) -> str:
        return self.text


# EOF
