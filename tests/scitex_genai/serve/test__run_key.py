"""The runner hands the key over, and lets nobody reach an engine that does not ask for it.

Process doubles on real temporary directories, as in ``test__run``.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import pytest

from scitex_genai._key_file import KeyFileError
from scitex_genai.serve._engine_key import GUARD_DIR, SIDECAR_KEY_ENV
from scitex_genai.serve._guarded import EngineOpenError
from scitex_genai.serve._run import EngineRunner

from .test__run import (
    KEY,
    _asks_for_its_key,
    _launch,
    _Proc,
    _runner,
    _sglang_launch,
    _Spawner,
)


def _open_to_everybody(method: str, url: str, key: str | None) -> int:
    return 200


class _LivingSpawner(_Spawner):
    """Hands out processes that live until they are ended, and keeps them."""

    def __init__(self) -> None:
        super().__init__()
        self.procs: list[tuple[str, _Proc]] = []

    def __call__(self, argv, stdout, stderr, env):
        self.calls.append((list(argv), dict(env)))
        proc = _Proc(10**6)
        self.procs.append((Path(argv[0]).name, proc))
        return proc


def _engine_env(spawner: _Spawner) -> dict[str, str]:
    return next(env for argv, env in spawner.calls if argv[1:2] == ["serve"])


def test_vllm_gets_the_key_and_the_guard_in_its_environment(tmp_path: Path):
    # Arrange
    spawner = _Spawner()
    runner, _ = _runner(tmp_path, spawner)

    # Act
    runner.run_once()
    env = _engine_env(spawner)

    # Assert
    assert (env["VLLM_API_KEY"], env["PYTHONPATH"]) == (KEY, str(GUARD_DIR))


def test_the_sidecar_gets_the_key_and_nothing_else_new(tmp_path: Path):
    # Arrange
    spawner = _Spawner()
    runner, _ = _runner(tmp_path, spawner, stop_after_starts=0)

    # Act
    runner.start_sidecar().join(timeout=5)
    env = spawner.calls[0][1]

    # Assert
    assert {k: v for k, v in env.items() if runner.launch.env.get(k) != v} == {
        SIDECAR_KEY_ENV: KEY
    }


def test_the_tunnel_does_not_get_the_key(tmp_path: Path):
    # Arrange
    spawner = _Spawner()
    runner, _ = _runner(tmp_path, spawner, stop_after_starts=0)

    # Act
    runner.start_tunnel().join(timeout=5)

    # Assert
    assert KEY not in str(spawner.calls)


def test_no_command_line_ever_holds_the_key(tmp_path: Path):
    # Arrange
    spawner = _Spawner()
    runner, _ = _runner(tmp_path, spawner)

    # Act
    runner.run_forever()

    # Assert
    assert KEY not in str([argv for argv, _ in spawner.calls])


def test_sglang_does_not_get_the_key_in_its_environment(tmp_path: Path):
    # Arrange
    spawner = _Spawner(engine_alive_polls=0)
    runner = EngineRunner(
        _sglang_launch(tmp_path),
        popen=spawner,
        http_get=lambda url: False,
        sleep=lambda seconds: None,
        idle_limit_s=1,
        poll_s=1,
    )
    runner.prepare()

    # Act
    runner.run_once()

    # Assert
    assert KEY not in str(spawner.calls)


def test_prepare_writes_the_private_file_that_sglang_reads(tmp_path: Path):
    # Arrange
    launch = _sglang_launch(tmp_path)

    # Act
    EngineRunner(launch, popen=_Spawner()).prepare()
    path = Path(launch.engine_config_path)

    # Assert
    assert (oct(path.stat().st_mode & 0o777), KEY in path.read_text()) == (
        "0o600",
        True,
    )


def test_prepare_refuses_a_missing_key_file(tmp_path: Path):
    # Arrange
    launch = _launch(tmp_path)
    Path(launch.api_key_file).unlink()

    # Act
    # Assert
    with pytest.raises(KeyFileError, match="API_KEY_FILE"):
        EngineRunner(launch, popen=_Spawner()).prepare()


def test_an_open_engine_ends_the_runner(tmp_path: Path):
    # Arrange
    runner, _ = _runner(tmp_path, _Spawner(), http_status=_open_to_everybody)

    # Act
    # Assert
    with pytest.raises(EngineOpenError, match="/v1/models without a key gave 200"):
        runner.run_forever()


def test_an_open_engine_is_never_given_a_tunnel(tmp_path: Path):
    # Arrange
    runner, _ = _runner(tmp_path, _Spawner(), http_status=_open_to_everybody)

    # Act
    with contextlib.suppress(EngineOpenError):
        runner.run_forever()

    # Assert
    assert not runner.tunnel_started


def test_an_open_engine_is_not_started_again(tmp_path: Path):
    # Arrange
    runner, _ = _runner(
        tmp_path, _Spawner(), stop_after_starts=5, http_status=_open_to_everybody
    )

    # Act
    with contextlib.suppress(EngineOpenError):
        runner.run_forever()

    # Assert
    assert runner.engine_starts == 1


def test_an_open_engine_is_stopped_with_everything_beside_it(tmp_path: Path):
    # Arrange
    spawner = _LivingSpawner()
    runner, _ = _runner(tmp_path, spawner, http_status=_open_to_everybody)
    runner.start_sidecar().join(timeout=5)

    # Act
    with contextlib.suppress(EngineOpenError):
        runner.run_once()

    # Assert
    assert {name: proc.alive_polls for name, proc in spawner.procs} == {
        "litellm": 0,
        "vllm": 0,
    }


def test_the_reason_stands_in_the_engine_log(tmp_path: Path):
    # Arrange
    runner, _ = _runner(tmp_path, _Spawner(), http_status=_open_to_everybody)

    # Act
    with contextlib.suppress(EngineOpenError):
        runner.run_once()

    # Assert
    assert "does not ask for its key" in Path(runner.launch.engine_log).read_text()


def test_the_check_comes_before_the_tunnel(tmp_path: Path):
    # Arrange
    tunnels = []

    def asked(method: str, url: str, key: str | None) -> int:
        tunnels.append(runner.tunnel_started)
        return _asks_for_its_key(method, url, key)

    runner, _ = _runner(tmp_path, _Spawner(), http_status=asked)

    # Act
    runner.run_once()

    # Assert
    assert (set(tunnels), runner.tunnel_started) == ({False}, True)
