"""Provider-agnostic conversation continuity.

A conversation keeps going when the user switches the AI model, and when a
destination falls back to another while its endpoint is down:

* :func:`history_budget` - tokens of history one destination is sent;
* :func:`fit_history` - the newest turns that fit that budget;
* :func:`switch_note` - the one system line a newly chosen model gets;
* :class:`Conversation` - all three for a conversation held in Python;
* :func:`estimate_tokens` - the conservative estimate the budget uses.

CLI: ``scitex-genai-conversation fit --budget N < turns.json``.
"""

from ._budget import (
    DEFAULT_HISTORY_TOKENS,
    DEFAULT_RESERVE_TOKENS,
    estimate_tokens,
    history_budget,
)
from ._conversation import Conversation
from ._history import fit_history, switch_note

__all__ = [
    "Conversation",
    "DEFAULT_HISTORY_TOKENS",
    "DEFAULT_RESERVE_TOKENS",
    "estimate_tokens",
    "fit_history",
    "history_budget",
    "switch_note",
]

# EOF
