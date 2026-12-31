"""``scitex-genai-serve`` reads real files, prints the launch on --dry-run, starts nothing."""

from __future__ import annotations

from pathlib import Path

import pytest

from scitex_genai.serve._cli import main
from scitex_genai.serve._guarded import EXIT_REFUSED

SETTINGS = (
    "serve:\n"
    "  base: {base}\n"
    "  cache_root: {base}/cache\n"
    "  bastion: bastion.example.org\n"
    "  bastion_user: me\n"
    "  litellm_master_key_file: /keys/litellm.key\n"
)
CONF = (
    "MODEL_PATH=/weights/model-a\n"
    "SERVED_NAME=model-a\n"
    "VLLM_PORT=8768\n"
    "LITELLM_PORT=4003\n"
    "TUNNEL_PORT=18773\n"
    "MAX_MODEL_LEN=1024\n"
    "API_KEY_FILE=/keys/model-a.key\n"
)


def _site(tmp_path: Path) -> list[str]:
    config = tmp_path / "config.yaml"
    config.write_text(SETTINGS.format(base=tmp_path / "base"))
    models = tmp_path / "models.d"
    models.mkdir()
    (models / "model-a.conf").write_text(CONF)
    return ["--config", str(config), "--models-dir", str(models)]


def test_dry_run_prints_the_engine_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    # Arrange
    argv = ["model-a", "--dry-run", *_site(tmp_path)]

    # Act
    main(argv)

    # Assert
    assert "--served-model-name model-a" in capsys.readouterr().out


def test_dry_run_exits_zero(tmp_path: Path):
    # Arrange
    argv = ["model-a", "--dry-run", *_site(tmp_path)]

    # Act
    rc = main(argv)

    # Assert
    assert rc == 0


def test_dry_run_can_inspect_canary_outside_slurm(tmp_path: Path):
    # Arrange
    config = tmp_path / "config.yaml"
    config.write_text(SETTINGS.format(base=tmp_path / "base"))
    root = Path(__file__).parents[3]
    models = root / "examples/serve"

    # Act
    rc = main(
        [
            "qwen38-27b-sglang-hicache-l2-canary",
            "--dry-run",
            "--config",
            str(config),
            "--models-dir",
            str(models),
        ]
    )

    # Assert
    assert rc == 0


def test_real_canary_launch_refuses_a_non_slurm_process(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    # Arrange
    config = tmp_path / "config.yaml"
    config.write_text(SETTINGS.format(base=tmp_path / "base"))
    root = Path(__file__).parents[3]
    models = root / "examples/serve"

    # Act
    rc = main(
        [
            "qwen38-27b-sglang-hicache-l2-canary",
            "--config",
            str(config),
            "--models-dir",
            str(models),
        ]
    )

    # Assert
    assert (rc, "requires SLURM_JOB_ID" in capsys.readouterr().err) == (2, True)


def test_canonical_l2_canary_dry_run_renders_hicache_without_starting(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    # Arrange
    config = tmp_path / "config.yaml"
    config.write_text(SETTINGS.format(base=tmp_path / "base"))
    root = Path(__file__).parents[3]
    models = root / "examples/serve"

    # Act
    rc = main(
        [
            "qwen38-27b-sglang-hicache-l2-canary",
            "--dry-run",
            "--config",
            str(config),
            "--models-dir",
            str(models),
        ]
    )
    output = capsys.readouterr().out

    # Assert
    assert (
        rc,
        "--hicache-size 32" in output,
        "--hicache-write-policy write_through" in output,
    ) == (
        0,
        True,
        True,
    )


def _script(path: Path, body: str) -> Path:
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return path


@pytest.mark.parametrize(
    ("answers", "asks_for_key", "said"),
    [
        ("only_reasons", True, "failed its self-test"),
        ("hangs", False, "does not ask for its key"),
    ],
)
def test_a_refused_engine_has_an_exit_code_of_its_own(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    start_engine,
    broken,
    engine_key_file: Path,
    answers: str,
    asks_for_key: bool,
    said: str,
):
    # Arrange
    engine = start_engine(broken[answers], asks_for_key=asks_for_key)
    silent = start_engine()
    silent.close()  # a port nobody listens on, for the sidecar
    program = _script(tmp_path / "program", "exec sleep 60")
    site = _site(tmp_path)
    with open(tmp_path / "config.yaml", "a") as config:
        config.write(f"  vllm_bin: {program}\n  litellm_bin: {program}\n")
        config.write(f"  logs: {tmp_path / 'logs'}\n")
    for path, old, new in (
        ("config.yaml", "/keys/litellm.key", str(engine_key_file)),
        ("models.d/model-a.conf", "/keys/model-a.key", str(engine_key_file)),
        ("models.d/model-a.conf", "8768", engine.root.rsplit(":", 1)[1]),
        ("models.d/model-a.conf", "4003", silent.root.rsplit(":", 1)[1]),
    ):
        file = tmp_path / path
        file.write_text(file.read_text().replace(old, new))

    # Act
    rc = main(["model-a", *site])

    # Assert
    assert (rc, said in capsys.readouterr().err) == (EXIT_REFUSED, True)


def test_list_prints_the_keys(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    # Arrange
    argv = ["--list", *_site(tmp_path)]

    # Act
    main(argv)

    # Assert
    assert capsys.readouterr().out.split() == ["model-a"]


def test_an_unknown_key_is_usage_error_naming_the_available(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    # Arrange
    argv = ["model-z", "--dry-run", *_site(tmp_path)]

    # Act
    rc = main(argv)

    # Assert
    assert (rc, "available: model-a" in capsys.readouterr().err) == (2, True)


def test_no_key_is_a_usage_error(tmp_path: Path):
    # Arrange
    argv = _site(tmp_path)

    # Act
    rc = main(argv)

    # Assert
    assert rc == 2


# ---------------------------------------------------------------------------
# `launch`: the fleet-side verb. --dry-run renders the hold body from real
# settings + conf files and books nothing; booking itself is exercised in
# test__launch.py through the injectable `book`.
# ---------------------------------------------------------------------------
LAUNCH_ARGS = ["--lease", "h100-pair", "--host", "spartan", "--gpus", "2", "--dry-run"]


def test_launch_dry_run_prints_one_step_per_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    # Arrange
    site = _site(tmp_path)
    (tmp_path / "models.d" / "model-b.conf").write_text(
        CONF.replace("8768", "8769").replace("4003", "4004").replace("18773", "18774")
    )
    argv = ["launch", "model-a", "model-b", *LAUNCH_ARGS, *site]

    # Act
    main(argv)

    # Assert
    assert [
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("_step ")
    ] == [
        "_step model-a &",
        "_step model-b &",
    ]


def test_launch_dry_run_exits_zero_and_books_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    # Arrange
    argv = ["launch", "model-a", *LAUNCH_ARGS, *_site(tmp_path)]

    # Act
    rc = main(argv)

    # Assert
    assert (rc, "booked" in capsys.readouterr().out) == (0, False)


def test_launch_refuses_an_unknown_key_naming_the_available(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    # Arrange
    argv = ["launch", "model-z", *LAUNCH_ARGS, *_site(tmp_path)]

    # Act
    rc = main(argv)

    # Assert
    assert (rc, "available: model-a" in capsys.readouterr().err) == (2, True)


def test_launch_refuses_to_book_a_lease_from_a_canary_runtime_profile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    # Arrange
    config = tmp_path / "config.yaml"
    config.write_text(SETTINGS.format(base=tmp_path / "base"))
    root = Path(__file__).parents[3]
    models = root / "examples/serve"
    argv = [
        "launch",
        "qwen38-27b-sglang-hicache-l2-canary",
        "--lease",
        "existing-canary",
        "--host",
        "hpc",
        "--gpus",
        "1",
        "--config",
        str(config),
        "--models-dir",
        str(models),
    ]

    # Act
    rc = main(argv)

    # Assert
    assert (rc, "srun --overlap" in capsys.readouterr().err) == (2, True)


def test_launch_requires_a_lease_name(tmp_path: Path):
    # Arrange
    argv = [
        "launch",
        "model-a",
        "--host",
        "spartan",
        "--gpus",
        "2",
        "--dry-run",
        *_site(tmp_path),
    ]

    # Act
    raised = _raised(lambda: main(argv))

    # Assert
    assert isinstance(raised, SystemExit)


# ---------------------------------------------------------------------------
# `selftest`: the gate of the launcher, by hand against any running server.
# ---------------------------------------------------------------------------
def _selftest_argv(engine, key_file: Path, tmp_path: Path) -> list[str]:
    return [
        "selftest",
        *("--base", engine.base, "--model", "model-a"),
        *("--key-file", str(key_file), "--out", str(tmp_path / "report.json")),
    ]


def test_selftest_passes_a_good_engine(
    tmp_path: Path, start_engine, engine_key_file: Path
):
    # Arrange
    argv = _selftest_argv(start_engine(), engine_key_file, tmp_path)

    # Act
    rc = main(argv)

    # Assert
    assert rc == 0


def test_selftest_fails_a_broken_engine(
    tmp_path: Path, start_engine, broken, engine_key_file: Path
):
    # Arrange
    engine = start_engine(broken["ignores_the_tool_result"])

    # Act
    rc = main(_selftest_argv(engine, engine_key_file, tmp_path))

    # Assert
    assert rc == 1


def test_selftest_help_names_the_whole_command(capsys: pytest.CaptureFixture[str]):
    # Arrange
    argv = ["selftest", "--help"]

    # Act
    _raised(lambda: main(argv))

    # Assert
    assert "usage: scitex-genai-serve selftest" in capsys.readouterr().out


def test_dry_run_shows_the_self_test(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    # Arrange
    argv = ["model-a", "--dry-run", *_site(tmp_path)]

    # Act
    main(argv)

    # Assert
    assert "selftest: model=model-a concurrency=4 tools=True" in capsys.readouterr().out


def _raised(call) -> BaseException | None:
    try:
        call()
    except BaseException as exc:  # noqa: BLE001 -- argparse exits with SystemExit
        return exc
    return None
