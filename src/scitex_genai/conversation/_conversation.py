"""A conversation that continues across a change of model, and across a fallback."""

from __future__ import annotations

from dataclasses import dataclass, field

from ._history import fit_history, switch_note


@dataclass
class Conversation:
    """The turns of one conversation and the model the user last chose.

    ``messages()`` builds a request for whichever destination serves the next
    turn: the history fitted to *that* destination's budget, plus one switch
    note when the user chose another model since the last answered turn. A
    fallback (the serving destination differs from the chosen one) is not a
    switch: it trims to its own budget, and the return sends everything again.
    ``record()`` keeps a turn only once it was answered, so a failed send is
    neither history nor a change.

    Example::

        convo = Conversation()
        msgs = convo.messages("Hello", chosen="Qwen4 · TSUBAME", budget_tokens=98304)
        ...  # send msgs to the model, get `answer`
        convo.record("Hello", answer, chosen="Qwen4 · TSUBAME")
    """

    turns: list[dict] = field(default_factory=list)
    #: The model chosen for the newest answered turn ("" before any).
    chosen: str = ""

    def switched(self, chosen: str) -> bool:
        """Whether *chosen* differs from the model of the last answered turn."""
        return bool(self.turns) and bool(self.chosen) and chosen != self.chosen

    def messages(
        self,
        prompt: str,
        *,
        chosen: str,
        budget_tokens: int,
        system: str = "",
    ) -> list[dict]:
        """``[system?, *history, switch note?, user]`` for the next turn."""
        messages = [{"role": "system", "content": system}] if system else []
        messages += fit_history(self.turns, budget_tokens)
        if self.switched(chosen):
            messages.append({"role": "system", "content": switch_note(chosen)})
        messages.append({"role": "user", "content": prompt})
        return messages

    def record(self, prompt: str, answer: str, *, chosen: str) -> None:
        """Keep an answered turn (call only after the model answered)."""
        self.turns += [
            {"role": "user", "text": prompt},
            {"role": "assistant", "text": answer},
        ]
        self.chosen = chosen


# EOF
