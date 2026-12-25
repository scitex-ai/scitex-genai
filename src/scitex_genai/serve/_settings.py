"""The ``serve:`` section of ``~/.scitex/genai/config.yaml``: where the site keeps things.

Everything an engine launch needs that is about the SITE rather than the
MODEL -- the scratch base, the log directory, the node-local cache root, the
vLLM and LiteLLM binaries, the bastion the reverse tunnel climbs, the file with
the sidecar's key (never the key, see ``_sidecar_key``) -- lives here, read
through scitex-config (direct -> file -> environment -> default), and never in
the package. Unlike the gateway there are no usable defaults for the base or the
bastion, so a missing section is an error that names the file, not a silent
launch into the wrong place.

    # ~/.scitex/genai/config.yaml
    serve:
      base: /scratch/<project>/<user>        # weights venv, generated files
      logs: /scratch/<project>/<user>/serve-logs
      cache_root: /tmp                       # NODE-LOCAL; keyed by engine, never by job
      vllm_bin: /scratch/.../vllm-venv/bin/vllm
      litellm_bin: /scratch/.../vllm-venv/bin/litellm
      cuda_home: /apps/.../CUDA/12.8.0       # optional
      bastion: bastion.example.org           # the -R target
      bastion_user: me
      proxy_command: "~/bin/cloudflared access ssh --hostname bastion.example.org"  # optional
      litellm_master_key_file: ~/.scitex/genai/litellm.key   # clients of the sidecar send this key
      litellm_host: 127.0.0.1                # where the sidecar listens; this is the default
      serve_bin: /scratch/.../vllm-venv/bin/scitex-genai-serve   # default: beside vllm_bin
      srun_bin: /apps/slurm/latest/bin/srun  # optional; pin it when srun is not on the batch PATH
"""

from __future__ import annotations

import getpass
from dataclasses import dataclass
from pathlib import Path

from scitex_config import ScitexConfig

from .._key_file import check_key_file
from ..gateway._settings import default_config_path
from ._sidecar_key import SETTING as KEY_SETTING
from ._sidecar_key import sidecar_key_steps

SECTION = "serve"


@dataclass(frozen=True)
class ServeSettings:
    """Site-level facts for launching engines; validated at construction."""

    base: Path
    logs: Path
    cache_root: Path
    vllm_bin: Path
    litellm_bin: Path
    bastion: str
    bastion_user: str
    #: The file with the key the sidecar's clients send.
    litellm_master_key_file: Path
    apptainer_bin: Path = Path("/usr/bin/apptainer")
    litellm_host: str = "127.0.0.1"
    cuda_home: Path | None = None
    proxy_command: str = ""
    serve_bin: Path | None = None
    srun_bin: Path | None = None
    source: Path | None = None

    def __post_init__(self) -> None:
        for name in (
            "base",
            "logs",
            "cache_root",
            "vllm_bin",
            "litellm_bin",
            "apptainer_bin",
        ):
            value = getattr(self, name)
            if not Path(value).is_absolute():
                raise ValueError(
                    f"serve.{name} must be an absolute path, got {str(value)!r}"
                )
        if self.cuda_home is not None and not Path(self.cuda_home).is_absolute():
            raise ValueError(
                f"serve.cuda_home must be absolute, got {str(self.cuda_home)!r}"
            )
        for name in ("serve_bin", "srun_bin"):
            value = getattr(self, name)
            if value is not None and not Path(value).is_absolute():
                raise ValueError(f"serve.{name} must be absolute, got {str(value)!r}")
        if self.serve_bin is None:
            object.__setattr__(
                self, "serve_bin", Path(self.vllm_bin).parent / "scitex-genai-serve"
            )
        key_file = check_key_file(self.litellm_master_key_file, name=KEY_SETTING)
        if not key_file:
            raise ValueError(f"{KEY_SETTING} is required")
        object.__setattr__(self, "litellm_master_key_file", Path(key_file))
        for name in ("bastion", "bastion_user", "litellm_host"):
            value = getattr(self, name)
            if not value or any(ch.isspace() for ch in value):
                raise ValueError(f"serve.{name} must be one non-empty token")


def load_serve_settings(config_path: Path | str | None = None) -> ServeSettings:
    """Read the ``serve:`` section; refuse, naming the file, when it is absent."""
    path = Path(config_path) if config_path is not None else default_config_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"serve needs {path} with a `{SECTION}:` section; it does not exist"
        )
    config = ScitexConfig(config_path=path)

    def get(key: str, default=None):
        return config.resolve(f"{SECTION}.{key}", default=default)

    base = get("base")
    if base is None:
        raise ValueError(f"{path}: `{SECTION}.base` is required")
    base_path = Path(str(base))
    given_directly = get("litellm_master_key") is not None
    key_file = get("litellm_master_key_file")
    if given_directly or not key_file:
        raise ValueError(sidecar_key_steps(str(path), given_directly=given_directly))
    return ServeSettings(
        base=base_path,
        logs=Path(str(get("logs", base_path / "serve-logs"))),
        cache_root=Path(str(get("cache_root", "/tmp"))),
        vllm_bin=Path(str(get("vllm_bin", base_path / "vllm-venv" / "bin" / "vllm"))),
        litellm_bin=Path(
            str(get("litellm_bin", base_path / "vllm-venv" / "bin" / "litellm"))
        ),
        bastion=str(get("bastion") or ""),
        bastion_user=str(get("bastion_user", getpass.getuser())),
        litellm_master_key_file=Path(str(key_file)),
        litellm_host=str(get("litellm_host", "127.0.0.1")),
        apptainer_bin=Path(str(get("apptainer_bin", "/usr/bin/apptainer"))),
        cuda_home=Path(str(get("cuda_home"))) if get("cuda_home") else None,
        proxy_command=str(get("proxy_command", "") or ""),
        serve_bin=Path(str(get("serve_bin"))) if get("serve_bin") else None,
        srun_bin=Path(str(get("srun_bin"))) if get("srun_bin") else None,
        source=path,
    )
