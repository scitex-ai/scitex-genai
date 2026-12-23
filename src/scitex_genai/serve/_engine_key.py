"""The key of a served engine: what the conf must say, and how the runner reads and hands it over.

The conf names a file (``API_KEY_FILE``). The key itself goes to vLLM and to the sidecar in their environment, and
to SGLang in a settings file only this user can read. It never becomes an argument: a command line can be read by
every user of the machine.
"""

from __future__ import annotations

import json
import os
import resource
import secrets
from collections.abc import Mapping
from pathlib import Path

from .._key_file import KeyFileError, read_key

SETTING = "API_KEY_FILE"
MIN_KEY_LENGTH = 32
#: The sidecar finds the engine's key in this variable; its config file only names it.
SIDECAR_KEY_ENV = "SCITEX_GENAI_ENGINE_KEY"
#: The folder with the middleware that asks for the key on every route of vLLM.
GUARD_DIR = Path(__file__).resolve().parent / "guard"
#: The launcher sets these itself.
_OWN_FLAGS = {"vllm": ("--api-key",), "sglang": ("--api-key", "--config")}


def missing_key_file(key: str, where: str) -> str:
    """What to do when an engine has no key file: the whole answer, ready to copy."""
    path = f"~/.scitex/genai/{key}.key"
    return (
        f"{where}: {SETTING} is not set, and an engine starts only with a key.\n"
        "1. Make the key file, on the machine that runs the engine:\n"
        f"   (umask 077; python3 -c 'import secrets; print(secrets.token_hex(32))' > {path})\n"
        "2. If a gateway sends requests to this engine: put the same file on the gateway's machine and "
        "name it in the engine's entry of gateway.inference_upstreams, before the engine starts:\n"
        f"   api_key_file: {path}\n"
        f"3. Add this line to {where}:\n"
        f"   {SETTING}={path}"
    )


def refuse_own_settings(
    engine: str, args: tuple[str, ...], env: Mapping[str, str]
) -> None:
    """A key given past ``API_KEY_FILE`` would be visible, or would replace the launcher's settings."""
    flags = {arg.partition("=")[0].replace("_", "-") for arg in args}
    clash = [flag for flag in _OWN_FLAGS[engine] if flag in flags]
    clash += [name for name in ("VLLM_API_KEY",) if name in env]
    if clash:
        raise ValueError(
            f"{', '.join(clash)}: the launcher sets this itself; name the key file with {SETTING}"
        )


def read_private_key(path: Path) -> str:
    """The engine's key; refuses a file that others can read, and a key too short to be one."""
    key = read_key(path, name=SETTING)
    if os.stat(path).st_mode & 0o077:
        raise KeyFileError(
            f"{SETTING} {path} can be read by other users; run: chmod 600 {path}"
        )
    if len(key) < MIN_KEY_LENGTH:
        raise KeyFileError(
            f"{SETTING} {path} holds a key shorter than {MIN_KEY_LENGTH} characters"
        )
    return key


def vllm_env(env: Mapping[str, str], key: str) -> dict[str, str]:
    """``env`` with the key and the folder of its guard, which vLLM's Python imports from."""
    given = env.get("PYTHONPATH", "")
    return {
        **env,
        "PYTHONPATH": os.pathsep.join(p for p in (str(GUARD_DIR), given) if p),
        "VLLM_API_KEY": key,
    }


def write_sglang_config(path: Path, engine: str, key: str) -> None:
    """SGLang's ``--config`` file with the key; at no moment can another user read it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = path.with_name(f"{path.name}.{secrets.token_hex(4)}")
    descriptor = os.open(fresh, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as handle:
        handle.write(
            f"# Written by scitex-genai serve for engine {engine}; do not edit.\n"
            f"api-key: {json.dumps(key)}\n"
        )
    os.replace(fresh, path)


def no_core_dumps() -> None:
    """A core dump of an engine holds prompts and replies. Child processes inherit the limit."""
    _, hard = resource.getrlimit(resource.RLIMIT_CORE)
    resource.setrlimit(resource.RLIMIT_CORE, (0, hard))
