"""``scitex-genai-conversation``: inspect what a destination would be sent.

    scitex-genai-conversation fit --budget 3000 < turns.json
    scitex-genai-conversation fit --context-tokens 131072 < turns.json
    scitex-genai-conversation budget --context-tokens 131072

``turns.json`` is a JSON list of ``{"role", "text"}``. ``fit`` writes the
kept turns as JSON and, on stderr, how many were kept of how many.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import TextIO

from ._budget import history_budget
from ._history import fit_history


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("fit", "write the newest turns that fit the budget"),
        ("budget", "write the history budget in tokens"),
    ):
        cmd = sub.add_parser(name, help=text)
        cmd.add_argument("--budget", type=int, default=0, help="history tokens")
        cmd.add_argument(
            "--context-tokens", type=int, default=0, help="the model's context size"
        )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Run the CLI; the streams default to the process's own."""
    stdin, stdout, stderr = (
        stdin or sys.stdin,
        stdout or sys.stdout,
        stderr or sys.stderr,
    )
    args = build_parser().parse_args(argv)
    budget = history_budget(
        history_tokens=args.budget, context_tokens=args.context_tokens
    )
    if args.command == "budget":
        stdout.write(f"{budget}\n")
        return 0
    turns = json.load(stdin)
    kept = fit_history(turns, budget)
    stdout.write(json.dumps(kept, ensure_ascii=False, indent=1) + "\n")
    stderr.write(f"kept {len(kept)} of {len(turns)} turns (budget {budget})\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())


# EOF
