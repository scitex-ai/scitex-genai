"""``scitex-genai-serve <key>``: serve one engine from the user's settings, inside an allocation.

    scitex-genai-serve qwen38-27b                  # settings + conf from ~/.scitex/genai
    scitex-genai-serve qwen38-27b --dry-run        # print the rendered launch, start nothing
    scitex-genai-serve --list                      # keys with a conf

and, from the FLEET side, the allocation that runs N of those steps::

    scitex-genai-serve launch qwen38-27b qwen38-27b-b --lease h100-pair \\
        --host spartan --gpus 2 --partition gpu-h100 --time 7-00:00:00
    scitex-genai-serve launch ... --dry-run        # print the hold body only

and, against any running server, the self-test an engine must pass before it is announced::

    scitex-genai-serve selftest --base http://127.0.0.1:8768/v1 --model my-model \\
        --key-file ~/.scitex/genai/my-model.key --out selftest.json

``launch`` books a PERSISTENT scitex-hpc lease whose body is one supervised
step per key (see ``_launch``); the lease owns the walltime resubmit.

An engine that failed its self-test or answers without its key is refused: exit
code 78, and ``launch`` does not start it again. After any other exit it does.

This runs ON THE NODE that holds the GPU (a SLURM step inside a held lease).
Where the allocation comes from is scitex-hpc's business; what runs inside it
is this.
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path

import scitex_logging as slogging
from scitex_dev.store import StoreError

from .._key_file import KeyFileError
from ._canary import publish_runtime_manifest, validate_runtime
from ._conf import list_engines, load_engine
from ._guarded import EXIT_REFUSED, EngineRefusedError
from ._launch import book_serve_lease, render_hold_body
from ._render import Launch, render
from ._run import EngineRunner
from ._settings import load_serve_settings
from .selftest import engine_selftest

log = slogging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "key", nargs="?", help="engine key: ~/.scitex/genai/models.d/<key>.conf"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="settings file (default: ~/.scitex/genai/config.yaml)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="engine confs (default: ~/.scitex/genai/models.d)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the rendered launch and exit"
    )
    parser.add_argument(
        "--list", action="store_true", help="print the engine keys that have a conf"
    )
    return parser


def _describe_selftest(launch: Launch) -> str:
    if launch.selftest is None:
        return "off"
    return " ".join(f"{name}={value}" for name, value in launch.selftest.items())


def describe(launch: Launch) -> str:
    """The launch as the shell lines it amounts to -- what --dry-run prints."""
    return "\n".join(
        [
            f"# engine {launch.key}",
            f"cache:   {launch.cache_dir}",
            f"health:  {launch.health_url}",
            f"{launch.engine_name}: {shlex.join(launch.engine_argv)}",
            f"litellm: {shlex.join(launch.litellm_argv)}",
            f"tunnel:  {shlex.join(launch.tunnel_argv)}",
            f"key:     {launch.api_key_file}",
            f"sidecar: {launch.litellm_url}, key {launch.litellm_key_file}",
            f"selftest: {_describe_selftest(launch)}",
            f"logs:    {launch.engine_log} {launch.litellm_log} {launch.tunnel_log}",
        ]
    )


LAUNCH = "launch"
SELFTEST = "selftest"


def build_launch_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scitex-genai-serve launch",
        description="Book a persistent scitex-hpc lease that serves the given engines, one per GPU.",
    )
    parser.add_argument("keys", nargs="+", help="engine keys (one step, one GPU each)")
    parser.add_argument(
        "--lease", required=True, help="lease name (the resource, not the model)"
    )
    parser.add_argument(
        "--host", required=True, help="scitex-hpc host alias of the cluster login"
    )
    parser.add_argument(
        "--gpus", required=True, help="SLURM --gpus spec, e.g. 2 or h100:2"
    )
    parser.add_argument(
        "--project", default="serve", help="scitex-hpc project name (default: serve)"
    )
    parser.add_argument("--partition", default=None)
    parser.add_argument("--time", default=None, help="walltime, e.g. 7-00:00:00")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="settings file (default: ~/.scitex/genai/config.yaml)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="engine confs (default: ~/.scitex/genai/models.d)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the hold body; book nothing"
    )
    return parser


def _launch_main(argv: list[str]) -> int:
    args = build_launch_parser().parse_args(argv)
    try:
        settings = load_serve_settings(args.config)
        models_dir = args.models_dir if args.models_dir is not None else None
        body = render_hold_body(
            args.keys, settings, models_dir=models_dir, config_path=args.config
        )
    except (FileNotFoundError, ValueError) as exc:
        log.error(f"scitex-genai-serve launch: {exc}")
        return 2
    if args.dry_run:
        sys.stdout.write(body + "\n")
        return 0
    canary_keys = [key for key in args.keys if load_engine(key, models_dir).canary_only]
    if canary_keys:
        joined = ", ".join(canary_keys)
        log.error(
            "scitex-genai-serve launch: canary-only profiles require a separately "
            f"held matching lease ({joined}); enter it with srun --overlap"
        )
        return 2
    lease = book_serve_lease(
        args.keys,
        settings,
        name=args.lease,
        project=args.project,
        host=args.host,
        gpus=args.gpus,
        partition=args.partition,
        time=args.time,
        models_dir=models_dir,
        config_path=args.config,
    )
    log.info(
        f"scitex-genai-serve: booked persistent lease {args.lease} on {args.host}: {lease}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == LAUNCH:
        return _launch_main(argv[1:])
    if argv and argv[0] == SELFTEST:
        return engine_selftest.main(argv[1:], prog="scitex-genai-serve selftest")
    args = build_parser().parse_args(argv)
    if args.list:
        for key in list_engines(args.models_dir):
            sys.stdout.write(key + "\n")
        return 0
    if not args.key:
        log.error("scitex-genai-serve: an engine key is required (see --list)")
        return 2
    try:
        settings = load_serve_settings(args.config)
        conf = load_engine(args.key, args.models_dir)
    except (FileNotFoundError, ValueError) as exc:
        log.error(f"scitex-genai-serve: {exc}")
        return 2
    runtime_env = dict(os.environ)
    manifest = None
    if not args.dry_run:
        try:
            manifest = validate_runtime(conf, runtime_env)
        except ValueError as exc:
            log.error(f"scitex-genai-serve: {exc}")
            return 2
    launch = render(settings, conf, runtime_env)
    if args.dry_run:
        sys.stdout.write(describe(launch) + "\n")
        return 0
    if manifest is not None:
        try:
            destination = publish_runtime_manifest(manifest)
        except StoreError as exc:
            log.error(
                f"scitex-genai-serve: cannot publish canary incarnation: {exc}"
            )
            return 2
        log.info(f"scitex-genai-serve: canary incarnation -> {destination}")
    try:
        EngineRunner(launch).run_forever()
    except EngineRefusedError as exc:
        log.error(f"scitex-genai-serve: {exc}")
        return EXIT_REFUSED
    except KeyFileError as exc:
        log.error(f"scitex-genai-serve: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
