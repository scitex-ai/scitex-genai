from __future__ import annotations

import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time

import httpx
import pytest

from scitex_genai.gateway._cli import main
from scitex_genai.gateway._log_summary import HTTP_LOGGERS, RequestLogSummary

SENT = "[relay] conv=ab12cd34 -> engine-a POST /v1/chat/completions bytes=812 queue_s=0.010"
DONE = "[relay] conv=ab12cd34 <- engine-a outcome=complete bytes=99 ttft_s=0.1 upstream_s=2.0 total_s={}"


@pytest.fixture
def told():
    """A summary, the lines it wrote and the timers it asked for."""
    lines, timers = [], []
    summary = RequestLogSummary(
        lines.append, schedule=lambda s, f: timers.append((s, f))
    )
    return summary, lines, timers


def access(status, path="/v1/models", client="127.0.0.1:5000"):
    return logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        (client, "GET", path, "1.1", status),
        None,
    )


def test_requests_that_went_well_become_one_line(told):
    # Arrange
    summary, lines, timers = told
    # Act
    for took in ("2.100", "7.500"):
        summary.journal("[request] request=1 agent=unknown phase=admission_queued")
        summary.journal(SENT)
        summary.journal(DONE.format(took))
        summary.journal(
            "[request] request=1 agent=unknown phase=completed outcome=complete"
        )
    timers[0][1]()
    # Assert
    assert (len(timers), lines) == (
        1,
        [
            "[summary] sent=2 complete=2 not_complete=0 http_errors=0 probe_errors=0 control=0 slowest_s=7.5 interval_s=60"
        ],
    )


@pytest.mark.parametrize(
    "line",
    [
        "[relay] conv=ab12cd34 <- engine-a outcome=client_disconnected bytes=1 total_s=1.0",
        "[request] request=1 phase=disconnected outcome=upstream_error",
        "[relay] conv=ab12cd34 rerouting before dispatch: engine-a",
        "[relay] conv=ab12cd34 <- engine-a ReadTimeout after 300.0s",
        "[relay] <- engine-a refused the gateway's key",
        "[relay-control] -> engine-a GET /v1/models failed=ConnectError after 0.1s",
        "[relay-control] -> engine-a GET /v1/models status=503 bytes=12 total_s=0.1",
        "[pool] engine-a answers again: back in rotation",
        "[external-audit] provider=x tokens=1",
        "a line of a later version",
    ],
)
def test_every_line_that_is_not_routine_is_written_at_once(told, line):
    # Arrange
    summary, lines, _ = told
    # Act
    summary.journal(line)
    # Assert
    assert lines == [line]


def test_an_answer_that_was_not_complete_is_counted_as_well(told):
    # Arrange
    summary, lines, _ = told
    summary.journal(
        "[relay] conv=a <- engine-a outcome=client_disconnected bytes=1 total_s=1.0"
    )
    # Act
    summary.flush()
    # Assert
    assert "not_complete=1" in lines[-1]


def test_an_idle_gateway_writes_nothing(told):
    # Arrange
    summary, lines, timers = told
    # Act
    summary.flush()
    # Assert
    assert (lines, timers) == ([], [])


def test_a_new_minute_starts_from_zero(told):
    # Arrange
    summary, lines, timers = told
    summary.journal(SENT)
    timers[0][1]()
    # Act
    summary.journal(DONE.format("1.0"))
    timers[1][1]()
    # Assert
    assert lines[1].startswith("[summary] sent=0 complete=1 ")


def test_good_answers_are_dropped_and_a_refusal_is_kept_once_a_minute(told):
    # Arrange
    summary, _, timers = told
    # Act
    kept = [
        summary.filter(access(status, client=f"127.0.0.1:{n}"))
        for n, status in enumerate((200, 401, 401, 404))
    ]
    timers[0][1]()
    kept.append(summary.filter(access(401)))
    # Assert
    assert kept == [False, True, False, True, True]


def test_repeated_refusals_are_in_the_count(told):
    # Arrange
    summary, lines, _ = told
    for _ in range(3):
        summary.filter(access(401))
    # Act
    summary.flush()
    # Assert
    assert "http_errors=3" in lines[0]


def test_a_missing_metrics_page_is_not_counted_as_a_failed_request(told, caplog):
    # Arrange
    summary, lines, _ = told
    client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(404))
    )
    with caplog.at_level(logging.INFO, logger="httpx"):
        for path in ("metrics", "metrics", "v1/models"):
            client.get(f"http://engine.example/{path}")
    for record in caplog.records:
        summary.filter(record)
    # Act
    summary.flush()
    # Assert
    assert "http_errors=1 probe_errors=2 " in lines[0]


def test_a_record_of_another_form_is_kept(told):
    # Arrange
    summary, _, _ = told
    record = logging.LogRecord(
        "httpx", logging.INFO, __file__, 1, "something new", None, None
    )
    # Act
    kept = summary.filter(record)
    # Assert
    assert kept


def test_the_status_is_read_from_the_lines_httpx_really_writes(told, caplog):
    # Arrange
    summary, _, _ = told
    answers = iter((200, 503))
    client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(next(answers)))
    )
    with caplog.at_level(logging.INFO, logger="httpx"):
        for _ in range(2):
            client.get("http://engine.example/metrics")
    # Act
    kept = [
        summary.filter(record) for record in caplog.records if record.name == "httpx"
    ]
    # Assert
    assert kept == [False, True]


def test_the_timer_writes_the_summary_by_itself():
    # Arrange
    written = threading.Event()
    summary = RequestLogSummary(lambda line: written.set(), interval_s=0.02)
    # Act
    summary.journal(SENT)
    # Assert
    assert written.wait(5)


def _run_until_stopped(tmp_path, level):
    """The status of one refused request, and all the gateway wrote until its stop."""
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    config = tmp_path / "config.yaml"
    config.write_text(
        f"gateway:\n  host: 127.0.0.1\n  port: {port}\n  inference_upstreams:\n"
        "    - {label: a, url: http://127.0.0.1:9, token_capacity: 1000}\n"
    )
    said = tmp_path / "said.txt"
    environment = {
        **os.environ,
        "SCITEX_GENAI_GATEWAY_API_KEY": "k",
        "SCITEX_DIR": str(tmp_path / "state"),
        "SCITEX_LOGGING_LEVEL": level,
    }
    with said.open("w") as out:
        gateway = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "scitex_genai.gateway._cli",
                "--config",
                str(config),
                "--request-log",
                "summary",
            ],
            env=environment,
            stdout=out,
            stderr=out,
        )
    status = None
    for _ in range(200):
        try:
            status = httpx.get(f"http://127.0.0.1:{port}/v1/models").status_code
            break
        except httpx.TransportError:
            time.sleep(0.1)
    gateway.send_signal(signal.SIGTERM)
    gateway.wait(20)
    return status, said.read_text()


def test_a_stop_by_systemd_does_not_lose_the_last_summary(tmp_path):
    # Arrange
    level = "INFO"
    # Act
    status, said = _run_until_stopped(tmp_path, level)
    # Assert
    assert (status, "http_errors=1" in said) == (401, True)


def test_a_log_level_that_hides_the_summary_is_said_at_the_start(tmp_path):
    # Arrange
    level = "WARNING"
    # Act
    _, said = _run_until_stopped(tmp_path, level)
    # Assert
    assert "--request-log summary: its lines are hidden" in said


def installed():
    return [
        f
        for name in HTTP_LOGGERS
        for f in logging.getLogger(name).filters
        if isinstance(f, RequestLogSummary)
    ]


@pytest.mark.parametrize(
    ("argv", "filters"), [([], 0), (["--request-log", "summary"], 2)]
)
def test_the_switch_puts_the_summary_in_place_while_serving(
    tmp_path, gateway_key_env, argv, filters
):
    # Arrange
    config = tmp_path / "config.yaml"
    config.write_text(
        "gateway:\n  inference_upstreams:\n    - {label: a, url: http://127.0.0.1:18773, token_capacity: 1000}\n"
    )
    gateway_key_env("test-key")
    seen = []
    # Act
    main(
        ["--config", str(config), *argv],
        server_runner=lambda app, **kw: seen.append(len(installed())),
    )
    # Assert
    assert (seen, installed()) == ([filters], [])
