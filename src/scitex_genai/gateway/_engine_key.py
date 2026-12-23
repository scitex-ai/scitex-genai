"""The key of one inference engine: read from its file for every request, sent instead of the caller's.

A caller proves itself to the gateway with the gateway's key. An engine that asks for a key has its own; the
caller's key means nothing there and must not travel on. ``api_key_file`` of an ``inference_upstreams`` entry
names the file. It is read again each time, so a key rewritten in place needs no restart. The key is never
logged and never part of an error message.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

_CALLER_CREDENTIALS = frozenset({"authorization", "x-api-key"})


class EngineKeyError(RuntimeError):
    """The key file of an engine is missing, unreadable, or does not hold one key."""


def check_key_file(value: object) -> str:
    """An absolute path (``~`` allowed), or "" for an engine without a key."""
    path = os.path.expanduser(str(value or "").strip())
    if path and not os.path.isabs(path):
        raise ValueError(f"api_key_file must be an absolute path, got {value!r}")
    return path


def read_engine_key(path: str) -> str:
    """The key in ``path``: one non-empty token, surrounding whitespace ignored."""
    try:
        with open(path, encoding="utf-8") as handle:
            key = handle.read().strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise EngineKeyError(
            f"cannot read api_key_file {path} ({type(exc).__name__})"
        ) from exc
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise EngineKeyError(f"api_key_file {path} does not hold exactly one key")
    return key


def engine_headers(headers: Mapping[str, str], key_file: str) -> dict[str, str]:
    """``headers`` as the engine should get them; unchanged for an engine without a key file."""
    if not key_file:
        return dict(headers)
    kept = {n: v for n, v in headers.items() if n.lower() not in _CALLER_CREDENTIALS}
    return kept | {"authorization": f"Bearer {read_engine_key(key_file)}"}
