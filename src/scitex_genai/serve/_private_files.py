"""Files of a launch that only their owner may read: configs that name or hold a key, and the logs."""

from __future__ import annotations

import os
import secrets
from pathlib import Path


def write_private(path: Path, text: str) -> None:
    """Write ``path`` with mode 0600; at no moment can another user read it, whatever was there before."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = path.with_name(f"{path.name}.{secrets.token_hex(4)}")
    descriptor = os.open(fresh, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as handle:
        handle.write(text)
    os.replace(fresh, path)


def open_private_log(path: Path) -> int:
    """A descriptor that appends to ``path``; the file is 0600, also when it existed with a wider mode.

    A program may print its settings when it starts, and what it prints is not in our hands.
    """
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
    except OSError:
        os.close(descriptor)
        raise
    return descriptor
