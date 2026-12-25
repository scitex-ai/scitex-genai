"""The self-test against real small HTTP servers, good ones and broken ones, and as a file copied alone."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from _waits import MUST_HAPPEN_S

from scitex_genai.serve.selftest import engine_selftest
from scitex_genai.serve.selftest.engine_selftest import main, run_selftest, summary

KEY = "k" * 64


def _states(report: dict) -> list[str]:
    return [report[name]["status"] for name in engine_selftest.CHECKS]


def _run(engine, key: str = KEY, **options) -> dict:
    return run_selftest(
        engine.base, key, "model-a", **{"timeout_s": MUST_HAPPEN_S, **options}
    )


def _argv(engine, key_file: Path, out: Path, *more: str) -> list[str]:
    return [
        *("--base", engine.base, "--model", "model-a"),
        *("--key-file", str(key_file), "--out", str(out)),
        *("--timeout", str(MUST_HAPPEN_S), *more),
    ]


def test_a_good_engine_passes_every_check(start_engine) -> None:
    # Arrange
    engine = start_engine()

    # Act
    report = _run(engine)

    # Assert
    assert (report["ok"], _states(report)) == (True, ["passed"] * 3)


@pytest.mark.parametrize(
    ("name", "states", "reason"),
    [
        (
            "ignores_the_tool_result",
            ["passed", "failed", "passed"],
            "the answer does not use the tool's result",
        ),
        (
            "writes_the_call_as_text",
            ["passed", "failed", "passed"],
            "the tool call came back as text",
        ),
        (
            "only_reasons",
            ["failed", "not tested", "not tested"],
            "the reply has no text (finish_reason stop, 1400 characters of reasoning)",
        ),
        (
            "only_reasons_about_tools",
            ["passed", "failed", "passed"],
            "no tool call: the reply has no text",
        ),
        (
            "fails_one_in_parallel",
            ["passed", "passed", "failed"],
            "concurrency failed 2 times; first: 1 of 4 requests failed; request 3: HTTP 500",
        ),
        (
            "miscounts",
            ["failed", "not tested", "not tested"],
            "the reply does not hold the right answer (5)",
        ),
        (
            "refuses_tools",
            ["passed", "failed", "passed"],
            "HTTP 400: no tool-call parser",
        ),
        (
            "is_no_chat",
            ["failed", "not tested", "not tested"],
            "the answer is not a chat completion",
        ),
    ],
)
def test_a_broken_engine_fails_for_its_own_reason(
    start_engine, broken, name, states, reason
) -> None:
    # Arrange
    engine = start_engine(broken[name])

    # Act
    report = _run(engine)

    # Assert
    assert (report["ok"], _states(report), reason in summary(report)) == (
        False,
        states,
        True,
    )


def test_a_wrong_key_fails_and_is_not_repeated(start_engine) -> None:
    # Arrange
    engine = start_engine()
    wrong = "wrong-" + "x" * 40

    # Act
    report = _run(engine, key=wrong)

    # Assert
    assert (report["ok"], "HTTP 401" in summary(report), wrong in str(report)) == (
        False,
        True,
        False,
    )


@pytest.mark.parametrize("name", ["hangs", "drips"])
def test_an_engine_that_never_finishes_is_given_up(start_engine, broken, name) -> None:
    # Arrange
    engine = start_engine(broken[name])
    started = time.monotonic()

    # Act
    report = _run(engine, timeout_s=0.5)
    took = time.monotonic() - started

    # Assert
    assert (
        "no complete answer within 0.5 s" in summary(report),
        took < MUST_HAPPEN_S,
    ) == (
        True,
        True,
    )


def _unlucky(good, times: int):
    """An engine that fails the first ``times`` tool questions, each with its own text."""
    left = iter(["miss A", "miss B"][:times])

    def answer(body: dict) -> object:
        if "tools" in body and body["messages"][-1]["role"] == "user":
            miss = next(left, None)
            if miss:
                return 500, miss
        return good(body)

    return answer


@pytest.mark.parametrize(
    ("times", "ok", "said"),
    [
        (0, True, "tool_call passed; concurrency"),
        (
            1,
            True,
            "tool_call passed at the second try; first: HTTP 500: miss A; concurrency",
        ),
        (
            2,
            False,
            "tool_call failed 2 times; first: HTTP 500: miss A; second: HTTP 500: miss B; concurrency",
        ),
    ],
)
def test_one_unlucky_answer_is_forgiven_and_shown(
    start_engine, times, ok, said
) -> None:
    # Arrange
    engine = start_engine(_unlucky(start_engine().answer, times))

    # Act
    report = _run(engine)

    # Assert
    assert (report["ok"], said in summary(report)) == (ok, True)


def test_only_the_failed_check_is_repeated(start_engine) -> None:
    # Arrange
    engine = start_engine(_unlucky(start_engine().answer, 1))

    # Act
    _run(engine)
    tools = sum("tools" in body for body in engine.seen)

    # Assert
    assert (tools, len(engine.seen) - tools) == (3, 5)


@pytest.mark.parametrize(
    ("name", "timeout_s"),
    [("hangs", 0.5), ("drips", 0.5), ("repeats_the_key", MUST_HAPPEN_S)],
)
def test_no_second_try_where_luck_plays_no_part(
    start_engine, broken, name, timeout_s
) -> None:
    # Arrange
    engine = start_engine(broken[name])

    # Act
    report = _run(engine, timeout_s=timeout_s)

    # Assert
    assert (report["chat"]["ok"], "earlier" in report["chat"]) == (False, False)


def test_parallel_chats_are_not_repeated_when_one_hangs(start_engine) -> None:
    # Arrange
    good = start_engine().answer

    def answer(body: dict) -> object:
        return "hang" if "(request 3)" in str(body["messages"]) else good(body)

    engine = start_engine(answer)

    # Act
    # The test lasts as long as this limit; the four other chats need room in it.
    report = _run(engine, tools=False, timeout_s=5)

    # Assert
    assert (report["concurrency"]["ok"], "earlier" in report["concurrency"]) == (
        False,
        False,
    )


def test_a_refused_connection_is_not_tried_again(start_engine) -> None:
    # Arrange
    engine = start_engine()
    engine.close()

    # Act
    report = _run(engine)

    # Assert
    assert "earlier" not in report["chat"]


def test_an_engine_that_is_gone_fails(start_engine) -> None:
    # Arrange
    engine = start_engine()
    engine.close()

    # Act
    report = _run(engine)

    # Assert
    assert "no usable answer: Connection refused" in report["chat"]["reason"]


def test_without_tools_the_tool_check_is_not_a_pass(start_engine, broken) -> None:
    # Arrange
    engine = start_engine(broken["refuses_tools"])

    # Act
    report = _run(engine, tools=False)

    # Assert
    assert (report["ok"], report["tool_call"]["ok"], _states(report)) == (
        True,
        None,
        ["passed", "not tested", "passed"],
    )


def test_the_chats_really_run_at_once(start_engine) -> None:
    # Arrange
    together = threading.Barrier(5)
    good = start_engine().answer

    def answer(body: dict) -> object:
        if "hash table" in body["messages"][-1]["content"]:
            together.wait(timeout=MUST_HAPPEN_S)
        return good(body)

    engine = start_engine(answer)

    # Act
    report = _run(engine, concurrency=5)

    # Assert
    assert report["concurrency"]["status"] == "passed"


def test_the_round_trip_has_the_shape_a_client_sends(start_engine) -> None:
    # Arrange
    engine = start_engine()

    # Act
    _run(engine)
    second = [body for body in engine.seen if "tools" in body][1]
    _, assistant, tool = second["messages"]

    # Assert
    assert (
        second["tool_choice"],
        assistant["tool_calls"][0]["id"],
        tool["role"],
        tool["tool_call_id"],
    ) == ("auto", "call-1", "tool", "call-1")


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("It is 21°C.", True),
        ("21.", True),
        ("21C and rain", True),
        ("121 degrees", False),
        ("In 2021", False),
        ("21.5 degrees", False),
        ("3.21", False),
    ],
)
def test_a_number_counts_only_as_a_whole(text, found) -> None:
    # Arrange
    wanted = "21"

    # Act
    held = engine_selftest._holds(text, wanted)

    # Assert
    assert held is found


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"concurrency": 0}, "concurrency must be within"),
        ({"concurrency": 65}, "concurrency must be within"),
        ({"timeout_s": 0}, "the timeout must be positive"),
        ({"base": "127.0.0.1:8000/v1"}, "the base URL must look like"),
        ({"base": "http://me:secret@127.0.0.1/v1"}, "the base URL may hold only"),
        ({"key": "two words"}, "the key must be one token"),
    ],
)
def test_a_wrong_call_is_refused(change, message) -> None:
    # Arrange
    call = {"base": "http://127.0.0.1:9/v1", "key": KEY, "model": "m", **change}

    # Act
    # Assert
    with pytest.raises(ValueError, match=message):
        run_selftest(**call)


def test_the_command_writes_the_report_and_exits_zero(
    start_engine, engine_key_file, tmp_path
) -> None:
    # Arrange
    out = tmp_path / "report.json"

    # Act
    code = main(_argv(start_engine(), engine_key_file, out))

    # Assert
    assert (code, json.loads(out.read_text())["ok"]) == (0, True)


def test_the_command_exits_one_when_a_check_failed(
    start_engine, broken, engine_key_file, tmp_path
) -> None:
    # Arrange
    engine = start_engine(broken["writes_the_call_as_text"])

    # Act
    code = main(_argv(engine, engine_key_file, tmp_path / "report.json"))

    # Assert
    assert code == 1


def test_the_command_never_shows_the_key(
    start_engine, broken, engine_key_file, tmp_path, capfd
) -> None:
    # Arrange
    out = tmp_path / "report.json"
    engine = start_engine(broken["repeats_the_key"])

    # Act
    main(_argv(engine, engine_key_file, out))
    shown = "".join(capfd.readouterr()) + out.read_text()

    # Assert
    assert ("key <redacted>" in shown, KEY in shown) == (True, False)


@pytest.mark.parametrize("missing", ["key", "out"])
def test_the_command_exits_two_for_a_path_it_cannot_use(
    start_engine, engine_key_file, tmp_path, missing
) -> None:
    # Arrange
    paths = {"key": engine_key_file, "out": tmp_path / "report.json"}
    paths[missing] = tmp_path / "nowhere" / "file"

    # Act
    # Assert
    with pytest.raises(SystemExit, match="2"):
        main(_argv(start_engine(), paths["key"], paths["out"]))


def test_the_file_works_alone_without_the_package(
    start_engine, engine_key_file, tmp_path
) -> None:
    # Arrange
    alone = tmp_path / "elsewhere" / "engine_selftest.py"
    alone.parent.mkdir()
    shutil.copy(engine_selftest.__file__, alone)
    argv = _argv(start_engine(), engine_key_file, tmp_path / "report.json")

    # Act
    # -I -S: neither this environment's packages nor its variables.
    done = subprocess.run(
        [sys.executable, "-I", "-S", str(alone), *argv],
        capture_output=True,
        text=True,
        timeout=4 * MUST_HAPPEN_S,
        check=False,
    )

    # Assert
    assert (done.returncode, done.stdout) == (
        0,
        "self-test passed: chat passed; tool_call passed; concurrency passed\n",
    )
