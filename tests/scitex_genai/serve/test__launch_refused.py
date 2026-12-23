"""The hold body at work: run by a real bash, with small programs in the place of ``srun`` and of the serve command.

An engine's program is one line of shell. Every start of it leaves a line in ``started``; ``wait_for release`` keeps it
running until the test lets it go.
"""

from __future__ import annotations

import dataclasses
import os
import signal
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from _waits import MUST_HAPPEN_S

from scitex_genai.serve._guarded import EXIT_REFUSED
from scitex_genai.serve._launch import render_hold_body

from .test__launch import _settings

REFUSED = f"exit {EXIT_REFUSED}"
CRASH_TWICE = f'[ "$(grep -c crashing started)" -le 2 ] && exit 1; {REFUSED}'
#: Bounded, so that nothing stays behind when a test fails.
UNTIL_RELEASED = (
    f"n=0; while [ ! -e release ] && [ $n -lt 2400 ]; do sleep 0.05; n=$((n+1)); done; "
    f"{REFUSED}"
)


class _Job:
    """One running hold body, in a folder of its own."""

    def __init__(self, folder: Path, engines: dict[str, str], before: str = "") -> None:
        self.folder = folder
        cases = "\n".join(f"  {key}) {line} ;;" for key, line in engines.items())
        serve = self._program(
            "serve", f'echo "$1" >> started\ncase "$1" in\n{cases}\nesac'
        )
        srun = self._program(
            "srun", 'while [ "$1" != bash ]; do shift; done\nexec "$@"'
        )
        settings = dataclasses.replace(_settings(srun=srun), serve_bin=serve)
        body = before + render_hold_body(list(engines), settings, restart_s=0)
        self.log = folder / "job.log"
        with open(self.log, "wb") as log:
            self.process = subprocess.Popen(
                ["bash", "-c", body],
                cwd=folder,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )

    def _program(self, name: str, text: str) -> Path:
        path = self.folder / name
        path.write_text(f"#!/bin/bash\n{text}\n")
        path.chmod(0o755)
        return path

    def starts(self, key: str) -> int:
        path = self.folder / "started"
        return path.read_text().split().count(key) if path.exists() else 0

    def wait_until(self, state) -> None:
        end = time.monotonic() + MUST_HAPPEN_S
        while not state() and time.monotonic() < end:
            time.sleep(0.01)

    def close(self) -> None:
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.process.wait()


@pytest.fixture
def start_job(tmp_path: Path) -> Iterator:
    jobs: list[_Job] = []

    def start(engines: dict[str, str], before: str = "") -> _Job:
        jobs.append(_Job(tmp_path, engines, before))
        return jobs[-1]

    yield start
    for job in jobs:
        job.close()


def test_a_refused_engine_is_not_started_again_and_the_job_ends(start_job) -> None:
    # Arrange
    job = start_job({"engine-a": REFUSED})

    # Act
    code = job.process.wait(timeout=MUST_HAPPEN_S)

    # Assert
    assert (job.starts("engine-a"), code) == (1, 1)


def test_the_log_says_why_and_what_to_do_in_one_line(start_job) -> None:
    # Arrange
    job = start_job({"engine-a": REFUSED})

    # Act
    job.process.wait(timeout=MUST_HAPPEN_S)
    lines = [line for line in job.log.read_text().splitlines() if "REFUSED" in line]

    # Assert
    assert [
        ("engine-a" in line, "self-test" in line, "correct its conf" in line)
        for line in lines
    ] == [(True, True, True)]


def test_a_crashed_engine_is_started_again(start_job) -> None:
    # Arrange
    job = start_job({"crashing": CRASH_TWICE})

    # Act
    job.process.wait(timeout=MUST_HAPPEN_S)

    # Assert
    assert job.starts("crashing") == 3


def test_the_other_engine_goes_on_when_one_is_refused(start_job) -> None:
    # Arrange
    job = start_job({"engine-a": REFUSED, "engine-b": UNTIL_RELEASED})

    # Act
    job.wait_until(lambda: "REFUSED" in job.log.read_text() and job.starts("engine-b"))
    time.sleep(0.5)  # time in which a wrong body would end, or start one of them again
    ended = job.process.poll()

    # Assert
    assert (ended, job.starts("engine-a"), job.starts("engine-b")) == (None, 1, 1)


def test_the_job_ends_non_zero_when_every_engine_is_refused(start_job) -> None:
    # Arrange
    job = start_job({"engine-a": REFUSED, "engine-b": UNTIL_RELEASED})
    job.wait_until(lambda: "REFUSED" in job.log.read_text())

    # Act
    (job.folder / "release").touch()
    code = job.process.wait(timeout=MUST_HAPPEN_S)

    # Assert
    assert (code, "no engine is left" in job.log.read_text()) == (1, True)


def test_the_engines_outlive_the_signal_that_resubmits_the_job(start_job) -> None:
    # Arrange
    job = start_job(
        {"engine-a": UNTIL_RELEASED}, before="trap 'touch resubmitted' USR1\n"
    )
    job.wait_until(lambda: job.starts("engine-a"))

    # Act
    job.process.send_signal(signal.SIGUSR1)
    job.wait_until((job.folder / "resubmitted").exists)
    time.sleep(0.5)  # time in which a wrong body would end

    # Assert
    assert ((job.folder / "resubmitted").exists(), job.process.poll()) == (True, None)
