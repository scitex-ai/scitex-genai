"""The key of an engine: what the conf must say, how it is read, and that no launch shows it."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scitex_genai._key_file import KeyFileError
from scitex_genai.serve._cli import describe
from scitex_genai.serve._conf import EngineConf, parse_engine_conf
from scitex_genai.serve._engine_key import (
    GUARD_DIR,
    read_private_key,
    vllm_env,
    write_sglang_config,
)
from scitex_genai.serve._render import render
from scitex_genai.serve._settings import ServeSettings

KEY = "k" * 64
CONF = (
    "MODEL_PATH=/weights/m\nSERVED_NAME=m\nVLLM_PORT=8768\nLITELLM_PORT=4003\n"
    "TUNNEL_PORT=18773\nMAX_MODEL_LEN=1024\n"
)
WITH_KEY = CONF + "API_KEY_FILE=/keys/m.key\n"
SGLANG = WITH_KEY + "ENGINE=sglang\nSGLANG_IMAGE=/images/sglang.sif\n"
SETTINGS = ServeSettings(
    base=Path("/scratch/me"),
    logs=Path("/scratch/me/logs"),
    cache_root=Path("/local"),
    vllm_bin=Path("/venv/bin/vllm"),
    litellm_bin=Path("/venv/bin/litellm"),
    bastion="bastion.example.org",
    bastion_user="me",
    litellm_master_key_file=Path("/keys/litellm.key"),
)


@pytest.fixture
def key_file(tmp_path: Path) -> Path:
    path = tmp_path / "m.key"
    path.write_text(KEY + "\n")
    path.chmod(0o600)
    return path


@pytest.mark.parametrize(
    "part",
    [
        "m.conf: API_KEY_FILE is not set",
        "   API_KEY_FILE=~/.scitex/genai/m.key",
        "   api_key_file: ~/.scitex/genai/m.key",
        "umask 077",
    ],
    ids=["what", "line_to_add", "gateway_entry", "how_to_make_it"],
)
def test_a_conf_without_a_key_file_is_told_exactly_what_to_do(part) -> None:
    # Arrange
    try:
        shown = str(parse_engine_conf("m", CONF))
    except ValueError as exc:
        shown = str(exc)

    # Act
    said = part in shown

    # Assert
    assert said


def test_the_gateway_comes_before_the_engine_in_the_instructions() -> None:
    # Arrange
    try:
        shown = str(parse_engine_conf("m", CONF))
    except ValueError as exc:
        shown = str(exc)

    # Act
    order = shown.index("api_key_file:") < shown.index("   API_KEY_FILE=")

    # Assert
    assert order


def test_a_conf_built_in_python_without_a_key_file_is_not_rendered() -> None:
    # Arrange
    conf = EngineConf(
        key="m",
        model_path=Path("/weights/m"),
        served_name="m",
        vllm_port=8768,
        litellm_port=4003,
        tunnel_port=18773,
        max_model_len=1024,
    )

    # Act
    # Assert
    with pytest.raises(ValueError, match="starts only with a key"):
        render(SETTINGS, conf, {})


def test_the_home_folder_in_the_path_is_expanded() -> None:
    # Arrange
    text = CONF + "API_KEY_FILE=~/m.key\n"

    # Act
    conf = parse_engine_conf("m", text)

    # Assert
    assert conf.api_key_file == Path.home() / "m.key"


@pytest.mark.parametrize(
    ("text", "named"),
    [
        (CONF + "API_KEY_FILE=keys/m.key\n", "API_KEY_FILE must be an absolute path"),
        (WITH_KEY + 'EXTRA_VLLM_ARGS="--api-key abc"\n', "--api-key"),
        (WITH_KEY + "export VLLM_API_KEY=abc\n", "VLLM_API_KEY"),
        (SGLANG + 'EXTRA_SGLANG_ARGS="--api-key=abc"\n', "--api-key"),
        (SGLANG + 'EXTRA_SGLANG_ARGS="--config /etc/other.yaml"\n', "--config"),
        (WITH_KEY + 'EXTRA_VLLM_ARGS="--enable-log-outputs"\n', "ALLOW_CONTENT_IN_LOG"),
        (WITH_KEY + "export VLLM_LOGGING_LEVEL=DEBUG\n", "ALLOW_CONTENT_IN_LOG"),
    ],
    ids=[
        "relative_path",
        "key_as_argument",
        "key_as_variable",
        "sglang_key",
        "sglang_config",
        "logged_replies",
        "debug_log",
    ],
)
def test_a_conf_that_shows_the_key_or_logs_content_is_refused(text, named) -> None:
    # Arrange
    conf = text

    # Act
    # Assert
    with pytest.raises(ValueError, match=named):
        parse_engine_conf("m", conf)


def test_a_conf_can_accept_content_in_the_log() -> None:
    # Arrange
    text = WITH_KEY + 'EXTRA_VLLM_ARGS="-sc {}"\nALLOW_CONTENT_IN_LOG=1\n'

    # Act
    conf = parse_engine_conf("m", text)

    # Assert
    assert conf.extra_vllm_args == ("-sc", "{}")


def test_a_debug_level_from_the_callers_environment_is_refused_too() -> None:
    # Arrange
    conf = parse_engine_conf("m", WITH_KEY)

    # Act
    # Assert
    with pytest.raises(ValueError, match="VLLM_LOGGING_LEVEL=DEBUG"):
        render(SETTINGS, conf, {"VLLM_LOGGING_LEVEL": "DEBUG"})


@pytest.mark.parametrize("text", [WITH_KEY, SGLANG], ids=["vllm", "sglang"])
def test_nothing_about_a_launch_shows_the_key(key_file: Path, text) -> None:
    # Arrange
    conf = parse_engine_conf("m", text.replace("/keys/m.key", str(key_file)))

    # Act
    launch = render(SETTINGS, conf, {"VLLM_API_KEY": KEY})

    # Assert
    assert KEY not in describe(launch) + repr(launch)


def test_vllm_is_started_with_the_guard() -> None:
    # Arrange
    conf = parse_engine_conf("m", WITH_KEY)

    # Act
    argv = render(SETTINGS, conf, {}).engine_argv

    # Assert
    assert argv[argv.index("--middleware") + 1] == "require_key.RequireKey"


def test_sglang_reads_its_key_from_a_read_only_file() -> None:
    # Arrange
    conf = parse_engine_conf("m", SGLANG)

    # Act
    argv = render(SETTINGS, conf, {}).engine_argv
    path = argv[argv.index("--config") + 1]

    # Assert
    assert f"{path}:{path}:ro" in argv[: argv.index("/images/sglang.sif")]


def test_the_sidecar_config_only_names_the_variable() -> None:
    # Arrange
    conf = parse_engine_conf("m", WITH_KEY)

    # Act
    config = yaml.safe_load(render(SETTINGS, conf, {}).litellm_config_text)

    # Assert
    assert {m["litellm_params"]["api_key"] for m in config["model_list"]} == {
        "os.environ/SCITEX_GENAI_ENGINE_KEY"
    }


def test_the_key_is_read_without_its_line_end(key_file: Path) -> None:
    # Arrange
    path = key_file

    # Act
    key = read_private_key(path)

    # Assert
    assert key == KEY


def test_a_key_file_that_others_can_read_is_refused(key_file: Path) -> None:
    # Arrange
    key_file.chmod(0o640)

    # Act
    # Assert
    with pytest.raises(KeyFileError, match="chmod 600"):
        read_private_key(key_file)


def test_a_short_key_is_refused(key_file: Path) -> None:
    # Arrange
    key_file.write_text("short")

    # Act
    # Assert
    with pytest.raises(KeyFileError, match="shorter than 32"):
        read_private_key(key_file)


def test_the_guard_comes_before_the_callers_own_modules() -> None:
    # Arrange
    env = {"PYTHONPATH": "/mine"}

    # Act
    path = vllm_env(env, KEY)["PYTHONPATH"]

    # Assert
    assert path == f"{GUARD_DIR}:/mine"


def test_the_sglang_file_holds_the_key(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "new" / "engine-m.yaml"

    # Act
    write_sglang_config(path, "m", KEY)

    # Assert
    assert yaml.safe_load(path.read_text()) == {"api-key": KEY}


def test_the_sglang_file_is_private_and_leaves_no_other_file(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "engine-m.yaml"
    path.write_text("old")
    path.chmod(0o644)

    # Act
    write_sglang_config(path, "m", KEY)

    # Assert
    assert [(p.name, oct(p.stat().st_mode & 0o777)) for p in tmp_path.iterdir()] == [
        ("engine-m.yaml", "0o600")
    ]


def test_an_engine_started_after_it_writes_no_core_dump() -> None:
    # Arrange
    child = "import resource; print(resource.getrlimit(resource.RLIMIT_CORE)[0])"
    parent = (
        "import subprocess, sys\n"
        "from scitex_genai.serve._engine_key import no_core_dumps\n"
        "no_core_dumps()\n"
        "subprocess.run([sys.executable, '-c', sys.argv[1]], check=True)\n"
    )

    # Act
    done = subprocess.run(
        [sys.executable, "-c", parent, child],
        capture_output=True,
        text=True,
        check=True,
    )

    # Assert
    assert done.stdout.split()[-1] == "0"
