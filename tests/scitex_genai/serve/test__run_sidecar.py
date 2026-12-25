"""An open sidecar ends the run, at any start of it; one that is not up yet holds nothing back.

Process doubles on real temporary directories, as in ``test__run``.
"""

from __future__ import annotations

import contextlib
import itertools
import threading
import time
from pathlib import Path

import pytest
from _waits import MUST_HAPPEN_S

from scitex_genai.serve._guarded import EngineOpenError
from scitex_genai.serve._run import EngineRunner

from .test__run import _answers_well, _asks_for_its_key, _Lasting, _launch, _Proc


class _Site:
    """Every process lasts until it is ended, but for the first ``short_sidecars`` sidecars.

    With ``until_tunnel`` the engine exits once a tunnel was started.
    """

    def __init__(self, *, short_sidecars: int = 0, until_tunnel: bool = False) -> None:
        self.short = [_Proc(1) for _ in range(short_sidecars)]
        self.until_tunnel = until_tunnel
        self.sidecar_started = threading.Event()
        self.started: list[tuple[str, _Proc]] = []

    def __call__(self, argv, stdout, stderr, env):
        name = Path(argv[0]).name
        proc = _Lasting(threading.Event())
        if name == "litellm" and self.short:
            proc = self.short.pop()
        self.started.append((name, proc))
        if name == "litellm":
            self.sidecar_started.set()
        if name == "ssh" and self.until_tunnel:
            self.last("vllm").terminate()
        return proc

    def last(self, name: str) -> _Proc:
        return [proc for given, proc in self.started if given == name][-1]

    def count(self, name: str) -> int:
        return [given for given, _ in self.started].count(name)


def _runner(
    tmp_path: Path, site: _Site, sidecar, engine=_asks_for_its_key
) -> EngineRunner:
    """``sidecar()`` is the status of every answer of the sidecar; ``engine`` answers for the engine."""

    def status(method: str, url: str, key: str | None) -> int:
        if ":4003/" in url:
            return sidecar()
        return engine(method, url, key)

    ticks = itertools.count(step=30)
    runner = EngineRunner(
        _launch(tmp_path),
        popen=site,
        sleep=lambda seconds: time.sleep(0.005),
        clock=lambda: float(next(ticks)),
        http_get=lambda url: True,
        http_status=status,
        selftest=_answers_well,
        log=lambda line: None,
    )
    runner.prepare()
    return runner


def test_an_open_sidecar_ends_the_run(tmp_path: Path) -> None:
    # Arrange
    runner = _runner(tmp_path, _Site(), lambda: 200)

    # Act
    # Assert
    with pytest.raises(EngineOpenError, match="sidecar .* /v1/models without a key"):
        runner.run_forever()


def test_everything_is_stopped_with_an_open_sidecar(tmp_path: Path) -> None:
    # Arrange
    site = _Site()
    runner = _runner(tmp_path, site, lambda: {0: 0}.get(site.count("ssh"), 200))

    # Act
    with contextlib.suppress(EngineOpenError):
        runner.run_forever()

    # Assert
    assert {name: proc.poll() for name, proc in site.started} == {
        "litellm": 0,
        "vllm": 0,
        "ssh": 0,
    }


def test_an_open_engine_is_stopped_with_the_sidecar_beside_it(tmp_path: Path) -> None:
    # Arrange
    site = _Site()
    runner = _runner(tmp_path, site, lambda: 401, engine=lambda method, url, key: 200)
    runner.start_sidecar()
    site.sidecar_started.wait(timeout=MUST_HAPPEN_S)

    # Act
    with contextlib.suppress(EngineOpenError):
        runner.run_once()
    runner._sidecar_thread.join(timeout=MUST_HAPPEN_S)

    # Assert
    assert {name: proc.poll() for name, proc in site.started} == {
        "litellm": 0,
        "vllm": 0,
    }


def test_the_reason_stands_in_the_sidecars_log(tmp_path: Path) -> None:
    # Arrange
    runner = _runner(tmp_path, _Site(), lambda: 200)

    # Act
    with contextlib.suppress(EngineOpenError):
        runner.run_forever()
    runner._sidecar_thread.join(timeout=MUST_HAPPEN_S)

    # Assert
    assert "does not ask for its key" in Path(runner.launch.litellm_log).read_text()


def test_a_sidecar_that_is_open_after_a_restart_ends_the_run(tmp_path: Path) -> None:
    # Arrange
    site = _Site(short_sidecars=1)
    runner = _runner(tmp_path, site, lambda: {1: 401}.get(site.count("litellm"), 200))

    # Act
    # Assert
    with pytest.raises(EngineOpenError, match="sidecar"):
        runner.run_forever()


def test_a_sidecar_that_is_not_up_yet_does_not_hold_back_the_tunnel(
    tmp_path: Path,
) -> None:
    # Arrange
    site = _Site(until_tunnel=True)
    runner = _runner(tmp_path, site, lambda: 0)
    runner.start_sidecar()

    # Act
    runner.run_once()
    runner.stop()

    # Assert
    assert site.count("ssh") == 1


def test_a_sidecar_that_only_gives_5xx_counts_as_open_in_the_end(
    tmp_path: Path,
) -> None:
    # Arrange
    runner = _runner(tmp_path, _Site(), lambda: 503)

    # Act
    # Assert
    with pytest.raises(EngineOpenError, match="without a key gave 503"):
        runner.run_forever()


def test_a_sidecar_that_refuses_after_a_5xx_is_fine(tmp_path: Path) -> None:
    # Arrange
    answers = iter([503, 401, 401])
    refused = threading.Event()
    site = _Site()

    def sidecar() -> int:
        code = next(answers)
        {401: refused.set}.get(code, refused.clear)()
        return code

    runner = _runner(tmp_path, site, sidecar)

    # Act
    runner.start_sidecar()
    refused.wait(timeout=MUST_HAPPEN_S)

    # Assert
    assert site.last("litellm").poll() is None
