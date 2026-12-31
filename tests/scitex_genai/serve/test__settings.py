"""The ``serve:`` section is read from a real file and refuses what it cannot use."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from scitex_genai.serve._settings import load_serve_settings

KEY_ENV = "SCITEX_SERVE_LITELLM_MASTER_KEY"
FILE_ENV = "SCITEX_SERVE_LITELLM_MASTER_KEY_FILE"
FILE_LINE = "  litellm_master_key_file: /keys/litellm.key\n"
GIVEN = "must-not-be-shown"
FULL = (
    "serve:\n"
    "  base: /scratch/site/me\n"
    "  cache_root: /local\n"
    "  cuda_home: /apps/cuda\n"
    "  bastion: bastion.example.org\n"
    "  bastion_user: me\n"
    "  proxy_command: /home/me/bin/cloudflared access ssh --hostname bastion.example.org\n"
    "  litellm_master_key_file: /keys/litellm.key\n"
)


@pytest.fixture
def clean_env() -> Iterator[None]:
    saved = dict(os.environ)
    os.environ.pop(KEY_ENV, None)
    os.environ.pop(FILE_ENV, None)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def _raised(call) -> BaseException | None:
    try:
        call()
    except Exception as exc:  # noqa: BLE001 -- the test names the type it expects
        return exc
    return None


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def test_explicit_values_are_read(tmp_path: Path, clean_env):
    # Arrange
    path = _write(tmp_path, FULL)

    # Act
    settings = load_serve_settings(path)

    # Assert
    assert (
        settings.base,
        settings.cache_root,
        settings.bastion,
        settings.bastion_user,
    ) == (
        Path("/scratch/site/me"),
        Path("/local"),
        "bastion.example.org",
        "me",
    )


def test_logs_and_binaries_default_under_base(tmp_path: Path, clean_env):
    # Arrange
    path = _write(tmp_path, FULL)

    # Act
    settings = load_serve_settings(path)

    # Assert
    assert (settings.logs, settings.vllm_bin, settings.litellm_bin) == (
        Path("/scratch/site/me/serve-logs"),
        Path("/scratch/site/me/vllm-venv/bin/vllm"),
        Path("/scratch/site/me/vllm-venv/bin/litellm"),
    )


def test_the_key_file_can_be_named_in_the_environment(tmp_path: Path, clean_env):
    # Arrange
    path = _write(tmp_path, FULL.replace(FILE_LINE, ""))
    os.environ[FILE_ENV] = "/keys/from-env.key"

    # Act
    settings = load_serve_settings(path)

    # Assert
    assert settings.litellm_master_key_file == Path("/keys/from-env.key")


def test_source_names_the_file(tmp_path: Path, clean_env):
    # Arrange
    path = _write(tmp_path, FULL)

    # Act
    settings = load_serve_settings(path)

    # Assert
    assert settings.source == path


def test_a_missing_file_is_refused_by_path(tmp_path: Path, clean_env):
    # Arrange
    absent = tmp_path / "none.yaml"

    # Act
    raised = _raised(lambda: load_serve_settings(absent))

    # Assert
    assert str(absent) in str(raised)


def test_a_missing_base_is_refused(tmp_path: Path, clean_env):
    # Arrange
    path = _write(tmp_path, "serve:\n  bastion: b\n  litellm_master_key_file: /k\n")

    # Act
    raised = _raised(lambda: load_serve_settings(path))

    # Assert
    assert "serve.base" in str(raised)


def test_a_missing_key_file_is_refused_with_the_line_to_add(tmp_path: Path, clean_env):
    # Arrange
    path = _write(tmp_path, FULL.replace(FILE_LINE, ""))

    # Act
    raised = _raised(lambda: load_serve_settings(path))

    # Assert
    assert "   litellm_master_key_file: ~/.scitex/genai/litellm.key" in str(raised)


def test_a_relative_base_is_refused(tmp_path: Path, clean_env):
    # Arrange
    path = _write(tmp_path, FULL.replace("/scratch/site/me", "relative/site"))

    # Act
    raised = _raised(lambda: load_serve_settings(path))

    # Assert
    assert isinstance(raised, ValueError)


@pytest.mark.parametrize(
    "part",
    [
        "serve.litellm_master_key (or SCITEX_SERVE_LITELLM_MASTER_KEY) gives the key itself",
        "umask 077",
        "   litellm_master_key_file: ~/.scitex/genai/litellm.key",
        "3. Remove the line litellm_master_key",
        "4. Clients of the sidecar then use the new key.",
    ],
    ids=["what", "make", "name", "remove", "clients"],
)
def test_a_key_in_the_config_is_refused_with_the_steps(tmp_path: Path, clean_env, part):
    # Arrange
    path = _write(tmp_path, FULL + f"  litellm_master_key: {GIVEN}\n")

    # Act
    raised = _raised(lambda: load_serve_settings(path))

    # Assert
    assert part in str(raised)


def test_a_key_in_the_environment_is_refused_too(tmp_path: Path, clean_env):
    # Arrange
    path = _write(tmp_path, FULL)
    os.environ[KEY_ENV] = GIVEN

    # Act
    raised = _raised(lambda: load_serve_settings(path))

    # Assert
    assert "3. Remove the line" in str(raised)


def test_the_refusal_does_not_show_the_key(tmp_path: Path, clean_env):
    # Arrange
    path = _write(tmp_path, FULL + f"  litellm_master_key: {GIVEN}\n")

    # Act
    raised = _raised(lambda: load_serve_settings(path))

    # Assert
    assert (type(raised), GIVEN in str(raised)) == (ValueError, False)


def test_a_relative_key_file_is_refused(tmp_path: Path, clean_env):
    # Arrange
    path = _write(tmp_path, FULL.replace("/keys/litellm.key", "litellm.key"))

    # Act
    raised = _raised(lambda: load_serve_settings(path))

    # Assert
    assert "serve.litellm_master_key_file must be an absolute path" in str(raised)


def test_the_sidecar_listens_on_this_machine_only_by_default(tmp_path: Path, clean_env):
    # Arrange
    path = _write(tmp_path, FULL)

    # Act
    settings = load_serve_settings(path)

    # Assert
    assert settings.litellm_host == "127.0.0.1"


def test_the_address_of_the_sidecar_is_a_setting(tmp_path: Path, clean_env):
    # Arrange
    path = _write(tmp_path, FULL + "  litellm_host: 192.0.2.7\n")

    # Act
    settings = load_serve_settings(path)

    # Assert
    assert settings.litellm_host == "192.0.2.7"
