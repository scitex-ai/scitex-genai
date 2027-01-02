"""Check a complete prompt against its model's context budget."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

_MODEL_LIMITS = {
    "gpt-4o": 128_000,
    "gpt-4o-2024-05-13": 128_000,
    "gpt-4o-2024-08-06": 128_000,
    "gpt-4o-2024-11-20": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-4o-mini-2024-07-18": 128_000,
    "gpt-5": 400_000,
    "gpt-5-2025-08-07": 400_000,
}
_MESSAGE_FIELDS = {"role", "content", "name"}
_CHAT_ROLES = {"system", "developer", "user", "assistant"}


@dataclass(frozen=True)
class ContextCheck:
    """Result in tokens. ``fits=None`` means the budget could not be checked."""

    fits: bool | None
    input_tokens: int | None
    context_size: int | None
    answer_tokens: int
    limit_source: Literal["model_table", "server"] | None
    count_source: Literal["tokenizer", "chat_estimate", "server"] | None
    reason: str | None = None

    @property
    def input_limit(self) -> int | None:
        if self.context_size is None:
            return None
        return max(0, self.context_size - self.answer_tokens)


class ContextOverflowError(ValueError):
    """The prompt and reserved answer exceed the context window."""

    def __init__(self, check: ContextCheck):
        self.check = check
        super().__init__(
            f"Input uses {check.input_tokens:,} tokens and {check.answer_tokens:,} "
            f"are reserved for the answer. The context limit is "
            f"{check.context_size:,} tokens."
        )


def _validate_tokens(value: int, name: str, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")


def _count(content: str | Sequence[Mapping[str, object]], model: str):
    from tiktoken import encoding_for_model

    if isinstance(content, str):
        return len(encoding_for_model(model).encode_ordinary(content)), "tokenizer"
    if not model.startswith("gpt-4o"):
        return None, None
    if any(
        not {"role", "content"} <= message.keys() <= _MESSAGE_FIELDS
        or any(not isinstance(value, str) for value in message.values())
        or message["role"] not in _CHAT_ROLES
        for message in content
    ):
        return None, None
    # OpenAI's published estimate includes message framing and reply priming.
    encode = encoding_for_model(model).encode_ordinary
    count = 3 + sum(
        3 + ("name" in message) + sum(len(encode(value)) for value in message.values())
        for message in content
    )
    return count, "chat_estimate"


def check_context(
    content: str | Sequence[Mapping[str, object]],
    *,
    model: str | None = None,
    context_size: int | None = None,
    answer_tokens: int = 1024,
    input_tokens: int | None = None,
) -> ContextCheck:
    """Check text or messages without shortening either.

    Pass the server-reported context size and prompt count when available. The
    server values take priority over the model table and the local tokenizer.
    An unknown model or unavailable count returns ``fits=None``. A prompt that
    exceeds the budget raises :class:`ContextOverflowError`.
    """
    _validate_tokens(answer_tokens, "answer_tokens", 0)
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ValueError("model must be a nonempty string")
    if not isinstance(content, str) and (
        not isinstance(content, Sequence)
        or isinstance(content, (bytes, bytearray))
        or not all(isinstance(message, Mapping) for message in content)
    ):
        raise ValueError("content must be text or a sequence of message objects")

    known_limit = _MODEL_LIMITS.get(model)
    limit_source = "server" if context_size is not None else None
    if context_size is not None:
        _validate_tokens(context_size, "context_size", 1)
    elif known_limit is not None:
        context_size, limit_source = known_limit, "model_table"

    count_source = None
    if input_tokens is not None:
        _validate_tokens(input_tokens, "input_tokens", 0)
        count_source = "server"
    elif known_limit is not None:
        try:
            input_tokens, count_source = _count(content, model)
        except OSError:
            # An unavailable tokenizer vocabulary gives no usable count.
            pass

    if context_size is None or input_tokens is None:
        reason = (
            "context_size_not_known"
            if context_size is None
            else "input_count_not_known"
        )
        return ContextCheck(
            None,
            input_tokens,
            context_size,
            answer_tokens,
            limit_source,
            count_source,
            reason,
        )
    fits = input_tokens + answer_tokens <= context_size
    result = ContextCheck(
        fits, input_tokens, context_size, answer_tokens, limit_source, count_source
    )
    if not fits:
        raise ContextOverflowError(result)
    return result
