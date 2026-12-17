"""A conversation continues across a model switch and across a fallback."""

import io
import json
import sys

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
    assert (
        estimate_tokens("あいう"),
        estimate_tokens("abcdef"),
        estimate_tokens(""),
    ) == (
        3,
        2,
        0,
    )


def test_the_budget_is_the_entrys_own_else_its_context_less_room_else_the_default():
    assert (
        history_budget(history_tokens=500, context_tokens=131072),
        history_budget(context_tokens=131072),
        history_budget(),
    ) == (500, 131072 - 32768, 3000)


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
    turns = [
        {"role": "system", "text": "no"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "text": "  "},
        "not a turn",
        {"role": "assistant", "text": "hello"},
    ]
    assert fit_history(turns, 100) == [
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


def test_the_cli_prints_the_kept_turns_and_the_budget(monkeypatch, capsys):
    # Arrange
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(_long_turns(40))))

    # Act
    fit_code = main(["fit", "--budget", "3000"])
    fit = capsys.readouterr()
    budget_code = main(["budget", "--context-tokens", "131072"])
    budget = capsys.readouterr()

    # Assert
    assert (
        fit_code,
        len(json.loads(fit.out)),
        fit.err.strip(),
        budget_code,
        budget.out.strip(),
    ) == (0, 8, "kept 8 of 40 turns (budget 3000)", 0, str(131072 - 32768))
