"""The runner announces an engine only after its self-test: a real HTTP server stands in for the engine.

Its process and the tunnel's are doubles, as in ``test__run``; the health check, the key check and the self-test are
the real ones and go over HTTP.
"""

from __future__ import annotations

import contextlib
import dataclasses
import time
from pathlib import Path

import pytest

from scitex_genai.serve._run import EngineRunner
from scitex_genai.serve._selftest_conf import EngineSelftestError, SelftestConf

from .test__run import KEY, _launch, _Spawner


class _Site:
    """A runner in front of one stand-in engine, and what it logged and started."""

    def __init__(self, tmp_path: Path, engine, **selftest) -> None:
        launch = _launch(tmp_path, selftest=SelftestConf(**selftest))
        self.lines: list[str] = []
        self.spawner = _Spawner()
        self.runner = EngineRunner(
            dataclasses.replace(
                launch, health_url=f"{engine.root}/health", litellm_url=engine.root
            ),
            popen=self.spawner,
            sleep=self._sleep,
            log=self.lines.append,
        )
        self.runner.prepare()

    def _sleep(self, seconds: float) -> None:
        time.sleep(0.005)
        if self.runner.engine_starts >= 3:
            self.runner.stop()

    def run(self) -> None:
        with contextlib.suppress(EngineSelftestError):
            self.runner.run_once()
        self.runner.stop()

    @property
    def log(self) -> str:
        return Path(self.runner.launch.engine_log).read_text()


def test_a_good_engine_is_announced_with_its_result(tmp_path, start_engine) -> None:
    # Arrange
    site = _Site(tmp_path, start_engine())

    # Act
    site.run()

    # Assert
    assert (
        "self-test passed: chat passed; tool_call passed; concurrency passed; tunnel"
        in site.lines[0]
    )


def test_an_engine_that_needed_a_second_try_is_announced_as_such(
    tmp_path, start_engine
) -> None:
    # Arrange
    good = start_engine().answer
    misses = iter([(500, "unlucky")])

    def answer(body: dict) -> object:
        return next(misses, None) or good(body) if "tools" in body else good(body)

    site = _Site(tmp_path, start_engine(answer))

    # Act
    site.run()

    # Assert
    assert (
        "tool_call passed at the second try; first: HTTP 500: unlucky" in site.lines[0]
    )


def test_the_self_test_comes_before_the_tunnel(tmp_path, start_engine) -> None:
    # Arrange
    good = start_engine().answer
    tunnels = []

    def answer(body: dict) -> object:
        tunnels.append(site.runner.tunnel_started)
        return good(body)

    site = _Site(tmp_path, start_engine(answer))

    # Act
    site.run()

    # Assert
    assert (tunnels, site.runner.tunnel_started) == ([False] * 7, True)


@pytest.mark.parametrize(
    "name", ["writes_the_call_as_text", "only_reasons", "fails_one_in_parallel"]
)
def test_a_broken_engine_is_not_announced(tmp_path, start_engine, broken, name) -> None:
    # Arrange
    site = _Site(tmp_path, start_engine(broken[name]))

    # Act
    site.run()

    # Assert
    assert (site.lines, site.runner.tunnel_started, site.spawner.argvs("ssh")) == (
        [],
        False,
        [],
    )


def test_a_broken_engine_is_stopped(tmp_path, start_engine, broken) -> None:
    # Arrange
    site = _Site(tmp_path, start_engine(broken["only_reasons"]))

    # Act
    site.run()

    # Assert
    assert site.runner._children["engine"].poll() == 0


def test_a_broken_engine_ends_the_run_and_is_not_started_again(
    tmp_path, start_engine, broken
) -> None:
    # Arrange
    site = _Site(tmp_path, start_engine(broken["only_reasons"]))

    # Act
    with contextlib.suppress(EngineSelftestError):
        site.runner.run_forever()

    # Assert
    assert site.runner.engine_starts == 1


def test_the_error_gives_the_reason_and_the_way_out(
    tmp_path, start_engine, broken
) -> None:
    # Arrange
    site = _Site(tmp_path, start_engine(broken["refuses_tools"]))

    # Act
    # Assert
    with pytest.raises(
        EngineSelftestError, match="400: no tool-call parser.*set SELFTEST_TOOLS=0"
    ):
        site.runner.run_once()


@pytest.mark.parametrize("asks_for_key", [True, False], ids=["test", "key_check"])
def test_an_engine_that_crashes_while_it_is_checked_is_started_again(
    tmp_path, start_engine, broken, asks_for_key
) -> None:
    # Arrange
    engine = start_engine(broken["only_reasons"], asks_for_key=asks_for_key)
    site = _Site(tmp_path, engine)
    # Alive for the first look, before /health; gone when the check has failed.
    site.spawner.engine_alive_polls = 1

    # Act
    site.runner.run_forever()

    # Assert
    assert (site.runner.engine_starts, site.runner.tunnel_started) == (3, False)


def test_the_reason_stands_in_the_engine_log(tmp_path, start_engine, broken) -> None:
    # Arrange
    site = _Site(tmp_path, start_engine(broken["refuses_tools"]))

    # Act
    site.run()

    # Assert
    assert "not announced: chat passed; tool_call failed (HTTP 400" in site.log


def test_the_key_is_not_in_the_log_when_the_engine_repeats_it(
    tmp_path, start_engine, broken
) -> None:
    # Arrange
    site = _Site(tmp_path, start_engine(broken["repeats_the_key"]))

    # Act
    site.run()

    # Assert
    assert ("key <redacted>" in site.log, KEY in site.log) == (True, False)


def test_an_engine_that_hangs_is_given_up(tmp_path, start_engine, broken) -> None:
    # Arrange
    site = _Site(tmp_path, start_engine(broken["hangs"]), timeout_s=0.5)

    # Act
    # Assert
    with pytest.raises(EngineSelftestError, match="no complete answer within 0.5 s"):
        site.runner.run_once()


def test_an_engine_without_tools_is_announced_as_not_tested(
    tmp_path, start_engine, broken
) -> None:
    # Arrange
    site = _Site(tmp_path, start_engine(broken["refuses_tools"]), tools=False)

    # Act
    site.run()

    # Assert
    assert "tool_call not tested (switched off)" in site.lines[0]


def test_switched_off_the_engine_is_asked_nothing_and_the_log_says_so(
    tmp_path, start_engine
) -> None:
    # Arrange
    engine = start_engine()
    site = _Site(tmp_path, engine, enabled=False)

    # Act
    site.run()

    # Assert
    assert (engine.seen, "self-test off; tunnel" in site.lines[0]) == ([], True)
