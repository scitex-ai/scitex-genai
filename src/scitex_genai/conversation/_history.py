"""The turns of a conversation that fit one destination's history budget."""

from __future__ import annotations

from ._budget import estimate_tokens

#: Upper bounds before the budget applies (what a client sends at most).
MAX_TURNS = 200
MAX_CHARS_EACH = 8000
ROLES = ("user", "assistant")


def switch_note(label: str) -> str:
    """The one system line a newly selected model gets; the history is kept."""
    return f"The user switched the AI model to {label}; continue the conversation."


def fit_history(
    turns,
    budget_tokens: int,
    *,
    max_turns: int = MAX_TURNS,
    max_chars_each: int = MAX_CHARS_EACH,
) -> list[dict]:
    """Chat messages for the newest *turns* that fit in *budget_tokens*.

    *turns* are ``{"role": "user"|"assistant", "text"|"content": str}``; other
    roles and empty turns are dropped, each text is cut to *max_chars_each*,
    and the oldest turns go first when the budget is short. A large-context
    model gets the whole conversation, a small one its tail.
    """
    if not isinstance(turns, (list, tuple)):
        return []
    cleaned = []
    for item in list(turns)[-max_turns:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        text = str(item.get("text") or item.get("content") or "").strip()
        if role in ROLES and text:
            cleaned.append({"role": role, "content": text[:max_chars_each]})
    kept, used = [], 0
    for message in reversed(cleaned):
        used += estimate_tokens(message["content"])
        if used > budget_tokens:
            break
        kept.append(message)
    return kept[::-1]


# EOF
