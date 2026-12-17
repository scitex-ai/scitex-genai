"""``scitex-genai-endpoints``: the named endpoints this user and project configure.

    scitex-genai-endpoints list [--json]
    scitex-genai-endpoints show NAME [--json]

Entries are read from ``endpoints:`` in ``~/.scitex/genai/config.yaml`` and
then ``<project>/.scitex/genai/config.yaml`` (the project wins per name);
``--config PATH`` (repeatable) reads those files instead. A key is never
printed: only where it is read from (``api_key_file`` / ``api_key_env``).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import TextIO

from ._config import config_paths, get, list_endpoints
from ._endpoint import EndpointError, UnknownEndpointError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scitex-genai-endpoints",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("list", "list the configured endpoints"),
        ("show", "show one endpoint (never its key)"),
    ):
        cmd = sub.add_parser(name, help=text)
        if name == "show":
            cmd.add_argument("name", help="endpoint name, e.g. tsubame")
        cmd.add_argument("--json", action="store_true", help="write JSON")
        cmd.add_argument(
            "--config",
            action="append",
            default=None,
            metavar="PATH",
            help="config.yaml to read instead of the user + project files",
        )
    return parser


def _key_source(entry: dict) -> str:
    if entry["api_key_file"]:
        return f"file {entry['api_key_file']}"
    if entry["api_key_env"]:
        return f"env {entry['api_key_env']}"
    return "none"


def main(
    argv: list[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Run the CLI; the streams default to the process's own."""
    stdout, stderr = stdout or sys.stdout, stderr or sys.stderr
    args = build_parser().parse_args(argv)
    try:
        if args.command == "list":
            entries = [ep.as_dict() for ep in list_endpoints(args.config)]
            if args.json:
                stdout.write(json.dumps(entries, ensure_ascii=False, indent=1) + "\n")
            elif not entries:
                read = args.config or [str(p) for p in config_paths()]
                stderr.write(f"no endpoints configured (read: {read})\n")
            else:
                for e in entries:
                    stdout.write(
                        f"{e['name']}\t{e['model']}\t{e['base_url']}\t"
                        f"key: {_key_source(e)}\n"
                    )
            return 0
        entry = get(args.name, paths=args.config).as_dict()
    except (UnknownEndpointError, EndpointError) as exc:
        stderr.write(f"error: {exc}\n")
        return 2
    if args.json:
        stdout.write(json.dumps(entry, ensure_ascii=False, indent=1) + "\n")
    else:
        entry = {**entry, "key": _key_source(entry)}
        for field in ("api_key_file", "api_key_env"):
            entry.pop(field)
        for key, value in entry.items():
            stdout.write(f"{key}: {value}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())


# EOF
