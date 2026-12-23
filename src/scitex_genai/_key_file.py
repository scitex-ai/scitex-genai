"""One key in one file: how the gateway and ``serve`` name it, check it and read it.

A key lives in a file, never in a setting, an argument or a message. Nothing here puts the content of the file
into an error; ``name`` is the setting under which the user knows the file.
"""

from __future__ import annotations

import os


class KeyFileError(RuntimeError):
    """A key file is missing, unreadable, or does not hold exactly one key."""


def check_key_file(value: object, *, name: str = "api_key_file") -> str:
    """An absolute path (``~`` allowed), or "" when nothing is set."""
    path = os.path.expanduser(str(value or "").strip())
    if path and not os.path.isabs(path):
        raise ValueError(f"{name} must be an absolute path, got {value!r}")
    return path


def read_key(path: str | os.PathLike[str], *, name: str = "api_key_file") -> str:
    """The key in ``path``: one non-empty token, surrounding whitespace ignored."""
    try:
        with open(path, encoding="utf-8") as handle:
            key = handle.read().strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise KeyFileError(f"cannot read {name} {path} ({type(exc).__name__})") from exc
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise KeyFileError(f"{name} {path} does not hold exactly one key")
    return key
