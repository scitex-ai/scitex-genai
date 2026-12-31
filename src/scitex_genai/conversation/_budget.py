"""How many tokens of history a destination is sent, and a provider-free estimate."""

from __future__ import annotations

#: Room kept for the system text, tools and the reply when only the model's
#: context size is known.
DEFAULT_RESERVE_TOKENS = 32768
#: The budget when nothing is known: small enough for a per-minute token limit
#: (Groq's free tier counts 8000 tokens a minute, system text included).
DEFAULT_HISTORY_TOKENS = 3000


def estimate_tokens(text: str) -> int:
    """A conservative token count: about one per Japanese character, one per
    three bytes of ASCII. No tokenizer is shared by every provider's model."""
    return -(-len(text.encode("utf-8")) // 3)


def history_budget(
    *,
    history_tokens: int = 0,
    context_tokens: int = 0,
    reserve_tokens: int = DEFAULT_RESERVE_TOKENS,
    default_tokens: int = DEFAULT_HISTORY_TOKENS,
) -> int:
    """Tokens of conversation history to send to one destination.

    Its own ``history_tokens`` when set; else its ``context_tokens`` less
    ``reserve_tokens``; else ``default_tokens``.
    """
    if history_tokens > 0:
        return history_tokens
    if context_tokens > 0:
        return max(0, context_tokens - reserve_tokens)
    return default_tokens


# EOF
