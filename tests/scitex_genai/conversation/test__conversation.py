"""A conversation continues across a model switch and across a fallback."""

import io
import json

from scitex_genai.conversation import (
    Conversation,
    estimate_tokens,
    fit_history,
    history_budget,
    switch_note,
)
from scitex_genai.conversation._cli import main


def _long_turns(n: int) -> list[dict]:
    # About 334 tokens each (1000 ASCII bytes / 3).
    return [
        {"role": "user" if i % 2 == 0 else "assistant", "text": f"{i:02d}" + "x" * 998}
        for i in range(n)
    ]


def test_the_estimate_counts_japanese_per_character_and_ascii_per_three_bytes():
    # Arrange
    texts = ("あいう", "abcdef", "")

    # Act
    counts = tuple(estimate_tokens(t) for t in texts)

    # Assert
    assert counts == (3, 2, 0)


def test_the_budget_is_the_entrys_own_else_its_context_less_room_else_the_default():
    # Arrange
    entries = (
        {"history_tokens": 500, "context_tokens": 131072},
        {"context_tokens": 131072},
        {},
    )

    # Act
    budgets = tuple(history_budget(**e) for e in entries)

    # Assert
    assert budgets == (500, 131072 - 32768, 3000)


def test_a_large_budget_keeps_everything_a_small_one_the_newest_tail():
    # Arrange
    turns = _long_turns(40)

    # Act
    large = fit_history(turns, history_budget(context_tokens=131072))
    small = fit_history(turns, 3000)

    # Assert
    assert (
        [m["content"][:2] for m in large],
        [m["content"][:2] for m in small],
    ) == ([f"{i:02d}" for i in range(40)], [f"{i:02d}" for i in range(32, 40)])


def test_other_roles_and_empty_turns_are_dropped_and_content_is_accepted():
    # Arrange
    turns = [
        {"role": "system", "text": "no"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "text": "  "},
        "not a turn",
        {"role": "assistant", "text": "hello"},
    ]

    # Act
    kept = fit_history(turns, 100)

    # Assert
    assert kept == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]


def test_a_switch_keeps_the_history_and_adds_one_note_a_fallback_adds_none():
    # Arrange
    convo = Conversation()
    convo.record("first question", "first answer", chosen="Qwen4 · TSUBAME")

    # Act
    same = convo.messages("again", chosen="Qwen4 · TSUBAME", budget_tokens=3000)
    # A fallback serves the turn on Groq; the user's choice is still TSUBAME.
    fallback = convo.messages("again", chosen="Qwen4 · TSUBAME", budget_tokens=6)
    switched = convo.messages(
        "now on groq", chosen="GPT-OSS 120B · Groq", budget_tokens=3000, system="S"
    )

    # Assert
    assert (same, fallback, switched) == (
        [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "again"},
        ],
        [
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "again"},
        ],
        [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "system", "content": switch_note("GPT-OSS 120B · Groq")},
            {"role": "user", "content": "now on groq"},
        ],
    )


def test_an_unanswered_send_is_neither_history_nor_a_change():
    # Arrange: nothing recorded yet (the first sends failed).
    convo = Conversation()

    # Act
    first = convo.messages("もしもし", chosen="Groq", budget_tokens=3000)
    convo.record("もしもし", "はい", chosen="Groq")
    after = convo.messages("続き", chosen="Groq", budget_tokens=3000)

    # Assert
    assert (first, [m["role"] for m in after]) == (
        [{"role": "user", "content": "もしもし"}],
        ["user", "assistant", "user"],
    )


def test_the_cli_writes_the_kept_turns_and_the_budget():
    # Arrange
    stdin = io.StringIO(json.dumps(_long_turns(40)))
    fit_out, fit_err, budget_out = io.StringIO(), io.StringIO(), io.StringIO()

    # Act
    fit_code = main(
        ["fit", "--budget", "3000"], stdin=stdin, stdout=fit_out, stderr=fit_err
    )
    budget_code = main(["budget", "--context-tokens", "131072"], stdout=budget_out)

    # Assert
    assert (
        fit_code,
        len(json.loads(fit_out.getvalue())),
        fit_err.getvalue().strip(),
        budget_code,
        budget_out.getvalue().strip(),
    ) == (0, 8, "kept 8 of 40 turns (budget 3000)", 0, str(131072 - 32768))
