"""The key of one inference engine: read from its file for every request, sent instead of the caller's.

A caller proves itself to the gateway with the gateway's key. An engine that asks for a key has its own; the
caller's key means nothing there and must not travel on. ``api_key_file`` of an ``inference_upstreams`` entry
names the file. It is read again each time, so a key rewritten in place needs no restart. The key is never
logged and never part of an error message.
"""

from __future__ import annotations

from collections.abc import Mapping

from .._key_file import KeyFileError as EngineKeyError
from .._key_file import check_key_file
from .._key_file import read_key as read_engine_key

__all__ = ["EngineKeyError", "check_key_file", "engine_headers", "read_engine_key"]

_CALLER_CREDENTIALS = frozenset({"authorization", "x-api-key"})


def engine_headers(headers: Mapping[str, str], key_file: str) -> dict[str, str]:
    """``headers`` as the engine should get them; unchanged for an engine without a key file."""
    if not key_file:
        return dict(headers)
    kept = {n: v for n, v in headers.items() if n.lower() not in _CALLER_CREDENTIALS}
    return kept | {"authorization": f"Bearer {read_engine_key(key_file)}"}
