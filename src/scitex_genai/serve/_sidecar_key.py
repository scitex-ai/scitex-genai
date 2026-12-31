"""The key clients of the LiteLLM sidecar use, by the same rule as the engine's: from a private file.

The sidecar holds the engine's key, so whoever may use the sidecar may use the engine. ``serve`` names the file in
``litellm_master_key_file``. A key written into the config, or given in SCITEX_SERVE_LITELLM_MASTER_KEY, is refused:
the config is read by more programs than the sidecar, and a variable is inherited by every process of the launch.
The file may be named in the environment, as SCITEX_SERVE_LITELLM_MASTER_KEY_FILE: a path is no secret.
"""

from __future__ import annotations

SETTING = "serve.litellm_master_key_file"
OLD_SETTING = "serve.litellm_master_key"
OLD_ENV = "SCITEX_SERVE_LITELLM_MASTER_KEY"
#: The sidecar finds its own key in this variable; its config file only names it.
MASTER_KEY_ENV = "SCITEX_GENAI_SIDECAR_KEY"


def sidecar_key_steps(where: str, *, given_directly: bool) -> str:
    """What to do when there is no key file, or when the key itself was given. Never shows that key."""
    path = "~/.scitex/genai/litellm.key"
    problem = (
        f"{OLD_SETTING} (or {OLD_ENV}) gives the key itself, and the sidecar takes its key only from a file"
        if given_directly
        else f"{SETTING} is not set, and the sidecar starts only with a key"
    )
    return (
        f"{where}: {problem}.\n"
        "1. Make the key file, on the machine that runs the sidecar:\n"
        f"   (umask 077; python3 -c 'import secrets; print(secrets.token_hex(32))' > {path})\n"
        f"2. Name it under `serve:` in {where}:\n"
        f"   litellm_master_key_file: {path}\n"
        f"3. Remove the line litellm_master_key from there, and {OLD_ENV} from the environment, if they are set.\n"
        "4. Clients of the sidecar then use the new key."
    )
