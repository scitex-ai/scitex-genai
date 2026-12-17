"""Named endpoints from the SciTeX config tree.

Entries live under ``endpoints:`` in ``config.yaml``, beside the ``serve:`` and
``gateway:`` sections::

    # ~/.scitex/genai/config.yaml        (user scope)
    # <project>/.scitex/genai/config.yaml (project scope, wins per name)
    endpoints:
      tsubame:
        label: Qwen · TSUBAME
        base_url: http://172.20.0.1:18780/v1
        model: qwen4-35b-a3b-fp8
        api_key_file: /run/secrets/tsubame/tsubame-serve.key
        context_tokens: 262144

Precedence, highest first: arguments given in Python (``get(name, model=...)``)
-> the project's file -> the user's file. A project entry replaces the user
entry of the same name whole. A key is never written in the file: an entry
names ``api_key_file`` (read again on every request) or ``api_key_env``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from scitex_config import load_yaml
from scitex_config._ecosystem import local_state

from ._endpoint import Endpoint, EndpointError, UnknownEndpointError

PKG = "genai"
CONFIG_NAME = "config.yaml"
SECTION = "endpoints"


def config_paths() -> list[Path]:
    """The files read, lowest precedence first: user scope, then project scope."""
    paths = [local_state.user_path(PKG, CONFIG_NAME)]
    project = local_state.find_project_scope(PKG)
    if project is not None:
        candidate = project / CONFIG_NAME
        if candidate not in paths:
            paths.append(candidate)
    return paths


def _entries(path: Path) -> dict[str, Endpoint]:
    if not path.is_file():
        return {}
    data = load_yaml(str(path)) or {}
    if not isinstance(data, dict):
        raise EndpointError(f"{path}: top level must be a mapping")
    section = data.get(SECTION) or {}
    if not isinstance(section, dict):
        raise EndpointError(f"{path}: '{SECTION}:' must map names to entries")
    return {
        str(name): Endpoint.from_mapping(str(name), raw, source=str(path))
        for name, raw in section.items()
    }


def load_endpoints(paths: Iterable[str | Path] | None = None) -> dict[str, Endpoint]:
    """Every configured endpoint by name (later files win per name)."""
    merged: dict[str, Endpoint] = {}
    for path in config_paths() if paths is None else [Path(p) for p in paths]:
        merged.update(_entries(Path(path).expanduser()))
    return merged


def list_endpoints(paths: Iterable[str | Path] | None = None) -> list[Endpoint]:
    """The configured endpoints, sorted by name."""
    return [ep for _, ep in sorted(load_endpoints(paths).items())]


def get(
    name: str | Endpoint,
    *,
    paths: Iterable[str | Path] | None = None,
    **overrides: Any,
) -> Endpoint:
    """The endpoint called *name*, with any field overridden by keyword.

    Parameters
    ----------
    name : str or Endpoint
        A configured name (``"tsubame"``), or an ``Endpoint`` to override.
    paths : list of path, optional
        Config files to read instead of the user + project ``config.yaml``.
    **overrides
        ``base_url``, ``model``, ``label``, ``api_key_file``, ``api_key_env``,
        ``context_tokens``; ``None`` values are ignored.

    Raises
    ------
    UnknownEndpointError
        No configured endpoint has that name; the message lists those that do
        and the files read.
    """
    if isinstance(name, Endpoint):
        return name.with_overrides(**overrides)
    paths = None if paths is None else [Path(p) for p in paths]
    found = load_endpoints(paths)
    if name not in found:
        read = [str(p) for p in (config_paths() if paths is None else paths)]
        raise UnknownEndpointError(
            f"Unknown endpoint {name!r}. Configured: {sorted(found) or 'none'}. "
            f"Read: {read}. Define it under '{SECTION}:' in one of those files."
        )
    return found[name].with_overrides(**overrides)


# EOF
