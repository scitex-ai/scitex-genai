"""The sidecar's key is read like the engine's, and no launch shows it."""

from __future__ import annotations

from pathlib import Path

import pytest

from scitex_genai._key_file import KeyFileError
from scitex_genai.serve._cli import describe
from scitex_genai.serve._conf import EngineConf
from scitex_genai.serve._render import litellm_url
from scitex_genai.serve._run import EngineRunner
from scitex_genai.serve._settings import ServeSettings

from .test__run import SIDECAR_KEY, _launch, _Spawner


def _mode(path: Path) -> str:
    return oct(path.stat().st_mode & 0o777)


def _url(host: str) -> str:
    settings = ServeSettings(
        base=Path("/scratch/me"),
        logs=Path("/scratch/me/logs"),
        cache_root=Path("/local"),
        vllm_bin=Path("/venv/bin/vllm"),
        litellm_bin=Path("/venv/bin/litellm"),
        bastion="bastion.example.org",
        bastion_user="me",
        litellm_master_key_file=Path("/keys/litellm.key"),
        litellm_host=host,
    )
    conf = EngineConf(
        key="m",
        model_path=Path("/weights/m"),
        served_name="m",
        api_key_file=Path("/keys/m.key"),
        vllm_port=8768,
        litellm_port=4003,
        tunnel_port=18773,
        max_model_len=1024,
    )
    return litellm_url(settings, conf)


def test_neither_the_launch_nor_its_description_shows_the_key(tmp_path: Path) -> None:
    # Arrange
    launch = _launch(tmp_path)

    # Act
    shown = repr(launch) + describe(launch)

    # Assert
    assert SIDECAR_KEY not in shown


def test_the_description_names_the_file(tmp_path: Path) -> None:
    # Arrange
    launch = _launch(tmp_path)

    # Act
    shown = describe(launch)

    # Assert
    assert f"sidecar: http://127.0.0.1:4003, key {tmp_path / 'litellm.key'}" in shown


def test_the_config_file_is_private_and_holds_no_key(tmp_path: Path) -> None:
    # Arrange
    launch = _launch(tmp_path)
    path = Path(launch.litellm_config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("older")
    path.chmod(0o644)

    # Act
    EngineRunner(launch, popen=_Spawner()).prepare()

    # Assert
    assert (_mode(path), SIDECAR_KEY in path.read_text()) == ("0o600", False)


def test_a_key_file_that_others_can_read_is_refused(tmp_path: Path) -> None:
    # Arrange
    launch = _launch(tmp_path)
    (tmp_path / "litellm.key").chmod(0o640)

    # Act
    # Assert
    with pytest.raises(KeyFileError, match="litellm_master_key_file .* chmod 600"):
        EngineRunner(launch, popen=_Spawner()).prepare()


def test_a_short_key_is_refused(tmp_path: Path) -> None:
    # Arrange
    launch = _launch(tmp_path)
    (tmp_path / "litellm.key").write_text("s" * 31)

    # Act
    # Assert
    with pytest.raises(KeyFileError, match="litellm_master_key_file .* shorter"):
        EngineRunner(launch, popen=_Spawner()).prepare()


def test_every_log_of_a_launch_is_private_also_an_older_one(tmp_path: Path) -> None:
    # Arrange
    launch = _launch(tmp_path)
    logs = [Path(p) for p in (launch.engine_log, launch.litellm_log, launch.tunnel_log)]
    logs[0].parent.mkdir(parents=True, exist_ok=True)
    logs[0].write_text("older")
    logs[0].chmod(0o644)

    # Act
    EngineRunner(launch, popen=_Spawner()).prepare()

    # Assert
    assert [_mode(path) for path in logs] == ["0o600"] * 3


@pytest.mark.parametrize(
    ("host", "url"),
    [
        ("127.0.0.1", "http://127.0.0.1:4003"),
        ("0.0.0.0", "http://127.0.0.1:4003"),
        ("::", "http://[::1]:4003"),
        ("192.0.2.7", "http://192.0.2.7:4003"),
    ],
)
def test_the_sidecar_is_asked_where_it_listens(host, url) -> None:
    # Arrange
    expected = url

    # Act
    asked = _url(host)

    # Assert
    assert asked == expected
