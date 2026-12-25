"""One line a minute instead of several lines for every request.

A busy gateway writes four to ten lines per request, and small writes without
end wear an SSD. With ``--request-log summary`` the lines of requests that went
well are counted and told once a minute. Only lines known to be routine are
counted: a fault, a reroute, a pool change and every kind of line this module
does not know are written at once, as before.
"""

from __future__ import annotations

import logging
import re
import threading
from collections import Counter
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from ._sglang_metrics import SGLANG_METRICS_PATH

INTERVAL_S = 60.0
#: Loggers that write one line per HTTP request, with the status at the end.
HTTP_LOGGERS = ("uvicorn.access", "httpx")

_OUTCOME = re.compile(r" outcome=(\S+)")
_SENT = re.compile(r"^\[relay\] conv=\S+ -> \S+ [A-Z]+ \S+ bytes=")
_CONTROL_OK = re.compile(r"^\[relay-control\] -> .* status=2\d\d ")
_TOTAL_S = re.compile(r" total_s=([0-9.]+)")


class RequestLogSummary:
    """Counts routine lines; passes every other line to ``write`` at once.

    ``schedule(seconds, function)`` starts the timer of one summary. A summary
    is due only after something was counted, so an idle gateway writes nothing.
    """

    def __init__(
        self,
        write: Callable[[str], None],
        *,
        interval_s: float = INTERVAL_S,
        schedule: Callable[[float, Callable[[], None]], None] | None = None,
    ) -> None:
        self._write = write
        self._interval_s = interval_s
        self._schedule = schedule or _start_timer
        self._lock = threading.Lock()
        self._counts: Counter[str] = Counter()
        self._told: set[tuple[str, str]] = set()
        self._slowest_s = 0.0
        self._due = False

    def journal(self, line: str) -> None:
        """The gateway's own lines (the ``journal`` of the backends)."""
        outcome = _OUTCOME.search(line)
        if outcome is not None and outcome[1] != "complete":
            if line.startswith("[relay] "):
                self._count("not_complete")
            self._write(line)
        elif line.startswith("[request] "):
            self._count()
        elif _SENT.match(line):
            self._count("sent")
        elif line.startswith("[relay] ") and outcome is not None:
            took = _TOTAL_S.search(line)
            self._count("complete", took_s=float(took[1]) if took else 0.0)
        elif _CONTROL_OK.match(line):
            self._count("control")
        else:
            self._write(line)

    def filter(self, record: logging.LogRecord) -> bool:
        """For :data:`HTTP_LOGGERS`: drop good answers, keep a first refusal.

        The same refusal of the same request line is written once per summary;
        its repetitions are counted. Whatever cannot be read is written.
        """
        status = _http_status(record)
        if status is None:
            return True
        if status < 400:
            self._count()
            return False
        self._count("probe_errors" if _is_own_probe(record) else "http_errors")
        kind = (record.name, _without_client(record))
        with self._lock:
            if kind in self._told:
                return False
            self._told.add(kind)
        return True

    def flush(self) -> None:
        """Write the summary of what was counted since the last one."""
        with self._lock:
            counts, slowest_s = self._counts, self._slowest_s
            self._counts, self._slowest_s = Counter(), 0.0
            self._told.clear()
            self._due = False
        if any(counts.values()):
            self._write(
                f"[summary] sent={counts['sent']} complete={counts['complete']} "
                f"not_complete={counts['not_complete']} "
                f"http_errors={counts['http_errors']} "
                f"probe_errors={counts['probe_errors']} control={counts['control']} "
                f"slowest_s={slowest_s:.1f} interval_s={self._interval_s:g}"
            )

    def _count(self, name: str = "", *, took_s: float = 0.0) -> None:
        if not name:
            return
        with self._lock:
            self._counts[name] += 1
            self._slowest_s = max(self._slowest_s, took_s)
            start, self._due = not self._due, True
        if start:
            self._schedule(self._interval_s, self.flush)


def flush_at_shutdown(app: Any, summary: RequestLogSummary) -> None:
    """Write the last summary while ``app`` shuts down.

    uvicorn passes a TERM (every ``systemctl stop``) on to the process after the
    shutdown, so nothing that follows the server call is sure to run.
    """
    serving = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(running: Any) -> AsyncIterator[Any]:
        async with serving(running) as state:
            yield state
        summary.flush()

    app.router.lifespan_context = lifespan


def _start_timer(seconds: float, function: Callable[[], None]) -> None:
    timer = threading.Timer(seconds, function)
    timer.daemon = True
    timer.start()


def _http_status(record: logging.LogRecord) -> int | None:
    """uvicorn: (client, method, path, version, status); httpx: (method, url,
    version, status, reason)."""
    args = record.args if isinstance(record.args, tuple) else ()
    position = {"uvicorn.access": 4, "httpx": 3}.get(record.name)
    if position is None or len(args) != 5 or not isinstance(args[position], int):
        return None
    return args[position]


def _is_own_probe(record: logging.LogRecord) -> bool:
    """Whether the gateway itself asked an engine for its metrics.

    An engine without that page refuses every time, while the requests go well.
    """
    if record.name != "httpx" or not isinstance(record.args, tuple):
        return False
    path = str(record.args[1]).partition("?")[0]
    return record.args[0] == "GET" and path.endswith(SGLANG_METRICS_PATH)


def _without_client(record: logging.LogRecord) -> str:
    args = record.args[1:] if record.name == "uvicorn.access" else record.args
    return " ".join(str(value) for value in args)


__all__ = ["HTTP_LOGGERS", "INTERVAL_S", "RequestLogSummary", "flush_at_shutdown"]
