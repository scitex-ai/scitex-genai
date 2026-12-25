"""Run ONE rendered launch and hold it: the engine, its sidecar, its tunnel.

This is the supervising half of the captured script, with the same three
loops -- restart vLLM after it exits, restart LiteLLM every time it exits,
re-establish the reverse tunnel every time it drops -- and one difference
that matters: readiness is progress-bounded (``_ready``), so a long JIT no
longer strands a healthy engine with no tunnel.

After every start of the engine a few routes are asked WITHOUT the key
(``_guarded``). If one of them answers, the engine is stopped and the runner
ends with ``EngineOpenError``: a restart would not close it.

Then the engine has to answer (``selftest/engine_selftest``): a chat, a tool
call with its round trip, several chats at once. ``/health`` says only that a
process is up. An engine that fails is stopped in the same way, with
``EngineSelftestError``; the conf can switch the test or its tool part off.
An engine whose process ends during the checks has crashed: that is no
refusal, and it is started again like after any other exit.

The tunnel is open only while a checked engine runs: it opens after both
checks and is closed when the engine exits. A gateway asks an engine directly
through the tunnel, so with a tunnel that outlived the engine it could send
requests to a restarted one before the check. The tunnel is back within
``tunnel_retry_s``, which is short beside the start of an engine.

The sidecar passes requests on with the engine's key, so it is asked too, by
its own rule. The thread that starts it asks it without a key, about once a
second, from every start on, restarts included:

- No answer: not up yet. There is nothing to reach, so nothing waits for it,
  neither the engine nor the tunnel (which does not lead to the sidecar), and
  there is no limit to this.
- Refused on every route asked: fine, until its next start.
- An answer that is no refusal: the run ends as for an open engine. Engine,
  sidecar and tunnel are stopped, and the runner raises ``EngineOpenError``.
- A 5xx says nothing yet. The sidecar has ``SIDECAR_SETTLE_S`` from its first
  one to refuse; after that it counts as open.

The keys are read from their files in ``prepare`` and handed over when a
process starts (``_engine_key``, ``_sidecar_key``). A changed key needs a
restart of the runner. The logs are readable by their owner only.

Process creation, sleeping and the clock are injected so the loops can be
driven in tests with hand-written doubles on real temporary directories.
"""

from __future__ import annotations

import os
import secrets
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import scitex_logging as slogging

from .._key_file import KeyFileError
from ._engine_key import (
    SIDECAR_KEY_ENV,
    no_core_dumps,
    read_private_key,
    vllm_env,
    write_sglang_config,
)
from ._guarded import (
    CLOSED_TO_ALL,
    OPEN,
    UNSETTLED,
    EngineOpenError,
    HttpStatus,
    ask_sidecar,
    http_status,
    what_is_wrong,
)
from ._private_files import open_private_log, write_private
from ._ready import READY, Readiness, probe_health, wait_ready
from ._render import CACHE_SUBDIRS, SGLANG_ENGINE_GENERATION_PLACEHOLDER, Launch
from ._selftest_conf import EngineSelftestError
from ._sidecar_key import MASTER_KEY_ENV
from ._sidecar_key import SETTING as SIDECAR_KEY_SETTING
from .selftest.engine_selftest import run_selftest, summary


def _log_message(message: str) -> None:
    """Default engine log line: prefix-free stdout via scitex-logging."""
    slogging.getPlainConsole(__name__).emit(message)


#: How long a process gets to end after SIGTERM before it is killed.
STOP_GRACE_S = 60.0
#: How long an engine that failed a check gets to turn out to have crashed.
CRASH_GRACE_S = 5
#: How long a sidecar may answer 5xx before that counts as not refusing.
SIDECAR_SETTLE_S = 60.0

Popen = Callable[..., Any]
Log = Callable[[str], None]


def _stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class EngineRunner:
    """Hold one engine for the life of the allocation."""

    def __init__(
        self,
        launch: Launch,
        *,
        popen: Popen = subprocess.Popen,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        http_get: Callable[[str], bool] = probe_health,
        http_status: HttpStatus = http_status,
        selftest: Callable[..., dict[str, Any]] = run_selftest,
        log: Log | None = None,
        engine_restart_s: float = 15.0,
        sidecar_restart_s: float = 10.0,
        sidecar_poll_s: float = 1.0,
        tunnel_retry_s: float = 20.0,
        idle_limit_s: float = 1800.0,
        poll_s: float = 15.0,
        engine_generation_factory: Callable[[], str] = lambda: secrets.token_hex(16),
    ) -> None:
        self.launch = launch
        self._popen = popen
        self._sleep = sleep
        self._clock = clock
        self._http_get = http_get
        self._http_status = http_status
        self._selftest = selftest
        self._log = log if log is not None else _log_message
        self.engine_restart_s = engine_restart_s
        self.sidecar_restart_s = sidecar_restart_s
        self.sidecar_poll_s = sidecar_poll_s
        self.tunnel_retry_s = tunnel_retry_s
        self.idle_limit_s = idle_limit_s
        self.poll_s = poll_s
        self._engine_generation_factory = engine_generation_factory
        self._stop = threading.Event()
        self._tunnel_thread: threading.Thread | None = None
        self._sidecar_thread: threading.Thread | None = None
        self._key = ""
        self._sidecar_key = ""
        #: Set, before anything is stopped, by the thread that finds the sidecar open.
        self._sidecar_problem = ""
        self._children: dict[str, Any] = {}
        #: Set while an engine runs that has passed the check; the tunnel waits for it.
        self._checked = threading.Event()
        #: Held while a tunnel is started and while the way is closed: no tunnel slips through between.
        self._tunnel_lock = threading.Lock()
        self.readiness: Readiness | None = None
        self.engine_starts = 0

    # -- preparation ---------------------------------------------------------
    def prepare(self) -> None:
        """The keys, the directories the launch expects, and the config files, written fresh."""
        if self.launch.api_key_file is None:
            raise KeyFileError(f"engine {self.launch.key} has no API_KEY_FILE")
        if self.launch.litellm_key_file is None:
            raise KeyFileError(f"engine {self.launch.key} has no {SIDECAR_KEY_SETTING}")
        self._key = read_private_key(self.launch.api_key_file)
        self._sidecar_key = read_private_key(
            self.launch.litellm_key_file, name=SIDECAR_KEY_SETTING
        )
        no_core_dumps()
        if self.launch.engine_config_path is not None:
            write_sglang_config(
                self.launch.engine_config_path, self.launch.key, self._key
            )
        for name in CACHE_SUBDIRS:
            Path(self.launch.env[name]).mkdir(parents=True, exist_ok=True)
        Path(self.launch.env["HOME"], ".cache", "flashinfer").mkdir(
            parents=True, exist_ok=True
        )
        for path in self.launch.writable_dirs:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".scitex-genai-write-probe"
            try:
                probe.write_bytes(b"")
                probe.unlink()
            except OSError as exc:
                raise RuntimeError(
                    f"engine writable directory is not writable: {path}"
                ) from exc
        for log_path in (
            self.launch.engine_log,
            self.launch.litellm_log,
            self.launch.tunnel_log,
        ):
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            os.close(open_private_log(log_path))
        write_private(
            Path(self.launch.litellm_config_path), self.launch.litellm_config_text
        )
        if self.launch.engine_preflight_argv is not None:
            proc = self._spawn(
                self.launch.engine_preflight_argv,
                self.launch.engine_log,
                self.launch.env,
            )
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(
                    "SGLang image capability validation failed; refusing to start "
                    f"{self.launch.key} (rc={rc}; see {self.launch.engine_log})"
                )

    # -- the three loops -----------------------------------------------------
    def _spawn(self, argv: tuple[str, ...], log_path: Path, env: dict[str, str]) -> Any:
        # The child has its own copy of the descriptor until it exits.
        with os.fdopen(open_private_log(log_path), "ab") as handle:
            return self._popen(
                list(argv), stdout=handle, stderr=subprocess.STDOUT, env=env
            )

    def _sidecar_loop(self) -> None:
        while not self._stop.is_set():
            proc = self._spawn(
                self.launch.litellm_argv,
                self.launch.litellm_log,
                {
                    **self.launch.env,
                    SIDECAR_KEY_ENV: self._key,
                    MASTER_KEY_ENV: self._sidecar_key,
                },
            )
            self._children["sidecar"] = proc
            if self._stop.is_set():
                proc.terminate()  # the run ended while this sidecar was being started
            self._watch_sidecar(proc)
            proc.wait()
            self._append(
                self.launch.litellm_log,
                f"[{_stamp()}] litellm exited; restart {self.sidecar_restart_s:.0f}s",
            )
            self._sleep(self.sidecar_restart_s)

    def _watch_sidecar(self, proc: Any) -> None:
        """Ask this start of the sidecar until it refuses, turns out to be open, or exits."""
        unsettled_since: float | None = None
        while proc.poll() is None and not self._stop.is_set():
            state, said = ask_sidecar(self.launch.litellm_url, self._http_status)
            if state == CLOSED_TO_ALL:
                return
            if state == UNSETTLED:
                now = self._clock()
                unsettled_since = now if unsettled_since is None else unsettled_since
                if now - unsettled_since >= SIDECAR_SETTLE_S:
                    state = OPEN
            if state == OPEN:
                self._refuse_open_sidecar(proc, said)
                return
            self._sleep(self.sidecar_poll_s)

    def _refuse_open_sidecar(self, proc: Any, said: str) -> None:
        """Stop everything from the sidecar's thread; the main thread raises (``_raise_open_sidecar``)."""
        self._sidecar_problem = (
            f"the sidecar of engine {self.launch.key} does not ask for its key as it "
            f"should, and everything was stopped: {said}"
        )
        self.stop()
        self._close_tunnel()
        self._end(proc)
        self._append(self.launch.litellm_log, f"[{_stamp()}] {self._sidecar_problem}")
        self._end_children()

    def _raise_open_sidecar(self) -> None:
        if self._sidecar_problem:
            self._end_children()  # also what was started while the other thread was stopping things
            raise EngineOpenError(self._sidecar_problem)

    def _tunnel_loop(self) -> None:
        while not self._stop.is_set():
            if not self._checked.wait(timeout=0.2):
                continue
            with self._tunnel_lock:
                if self._stop.is_set() or not self._checked.is_set():
                    continue
                self._append(
                    self.launch.tunnel_log,
                    f"[{_stamp()}] establishing {self.launch.tunnel_argv[-2]}",
                )
                proc = self._spawn(
                    self.launch.tunnel_argv,
                    self.launch.tunnel_log,
                    self.launch.tunnel_env,
                )
                self._children["tunnel"] = proc
            rc = proc.wait()
            if rc == 0:
                self._append(
                    self.launch.tunnel_log,
                    f"[{_stamp()}] WARNING: ssh -N returned 0 immediately; multiplexing may be active",
                )
            self._append(
                self.launch.tunnel_log,
                f"[{_stamp()}] tunnel exited rc={rc}; retry in {self.tunnel_retry_s:.0f}s",
            )
            self._sleep(self.tunnel_retry_s)

    def start_sidecar(self) -> threading.Thread:
        thread = threading.Thread(
            target=self._sidecar_loop, name=f"litellm-{self.launch.key}", daemon=True
        )
        thread.start()
        self._sidecar_thread = thread
        return thread

    def start_tunnel(self) -> threading.Thread:
        thread = threading.Thread(
            target=self._tunnel_loop, name=f"tunnel-{self.launch.key}", daemon=True
        )
        thread.start()
        self._tunnel_thread = thread
        return thread

    @property
    def tunnel_started(self) -> bool:
        return self._tunnel_thread is not None

    # -- the engine ------------------------------------------------------------
    @staticmethod
    def _end(proc: Any) -> None:
        """SIGTERM, then SIGKILL after a grace period; returns when the process is gone."""
        proc.terminate()
        try:
            proc.wait(timeout=STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def _end_children(self) -> None:
        for child in list(self._children.values()):
            if child.poll() is None:
                self._end(child)

    def _refuse_engine(self, proc: Any, error: RuntimeError) -> None:
        """Stop everything this runner started: an engine that must not be served is not started again."""
        self.stop()
        self._end(proc)
        self._end_children()
        self._append(self.launch.engine_log, f"[{_stamp()}] {error}")
        raise error

    def _crashed(self, proc: Any) -> bool:
        """Has the engine's process ended? It stops answering a moment before it is gone."""
        for _ in range(CRASH_GRACE_S):
            if proc.poll() is not None:
                return True
            self._sleep(1.0)
        return proc.poll() is not None

    def _test_engine(self, proc: Any) -> str:
        """What the READY line says about the self-test; "" if the engine crashed; raises if it failed."""
        if self.launch.selftest is None:
            return "self-test off"
        report = self._selftest(
            self.launch.health_url.removesuffix("/health") + "/v1",
            self._key,
            **self.launch.selftest,
        )
        self._raise_open_sidecar()  # then the engine did not answer because it was stopped
        result = summary(report)
        if not report["ok"]:
            if self._crashed(proc):
                return ""
            message = (
                f"engine {self.launch.key} answers /health but failed its self-test; it "
                f"was stopped and is not announced: {result}"
            )
            if report["tool_call"]["ok"] is False:
                message += ". If it is not meant to call tools, set SELFTEST_TOOLS=0 in its conf"
            self._refuse_engine(proc, EngineSelftestError(message))
        self._append(self.launch.engine_log, f"[{_stamp()}] self-test passed: {result}")
        return f"self-test passed: {result}"

    def _close_tunnel(self) -> None:
        """No way in until the next engine has passed the check."""
        with self._tunnel_lock:
            self._checked.clear()
            tunnel = self._children.get("tunnel")
        if tunnel is not None and tunnel.poll() is None:
            self._end(tunnel)

    def run_once(self) -> Readiness:
        """Start the engine, wait for it, check and test it, open the tunnel, hold until it exits."""
        self.engine_starts += 1
        self._append(
            self.launch.engine_log, f"[{_stamp()}] starting engine {self.launch.key}"
        )
        engine_argv = self.launch.engine_argv
        if self.launch.engine_name == "sglang":
            generation = self._engine_generation_factory()
            if len(generation) != 32 or any(
                ch not in "0123456789abcdef" for ch in generation
            ):
                raise RuntimeError(
                    "engine generation factory must return lowercase hex"
                )
            engine_argv = tuple(
                value.replace(SGLANG_ENGINE_GENERATION_PLACEHOLDER, generation)
                for value in engine_argv
            )
            if engine_argv == self.launch.engine_argv:
                raise RuntimeError(
                    "SGLang launch is missing its generation placeholder"
                )
        env = self.launch.env
        if self.launch.engine_name == "vllm":
            env = vllm_env(env, self._key)
        proc = self._spawn(engine_argv, self.launch.engine_log, env)
        self._children["engine"] = proc
        self._raise_open_sidecar()  # found open while this engine was being started
        readiness = wait_ready(
            self.launch.health_url,
            process_alive=lambda: proc.poll() is None,
            cache_dir=self.launch.cache_dir,
            idle_limit_s=self.idle_limit_s,
            poll_s=self.poll_s,
            http_get=self._http_get,
            clock=self._clock,
            sleep=self._sleep,
        )
        self.readiness = readiness
        if readiness.state == READY:
            problem = what_is_wrong(
                self.launch.health_url.removesuffix("/health"),
                self._key,
                sleep=self._sleep,
                status=self._http_status,
            )
            self._raise_open_sidecar()  # then the engine did not answer because it was stopped
            if problem and not self._crashed(proc):
                self._refuse_engine(
                    proc,
                    EngineOpenError(
                        f"engine {self.launch.key} does not ask for its key as it should "
                        f"and was stopped: {problem}"
                    ),
                )
            tested = "" if problem else self._test_engine(proc)
            if tested:
                self._checked.set()
                if not self.tunnel_started:
                    self.start_tunnel()
                self._log(
                    f"[serve] === READY: {self.launch.key} {self.launch.health_url} after "
                    f"{readiness.waited_s:.0f}s; {tested}; tunnel {self.launch.tunnel_argv[-2]} -- holding ==="
                )
            else:
                self._log(
                    f"[serve] engine {self.launch.key} exited while it was checked; not announced"
                )
        else:
            self._log(f"[serve] engine {self.launch.key} not ready: {readiness.reason}")
        proc.wait()
        self._close_tunnel()
        self._raise_open_sidecar()
        self._append(
            self.launch.engine_log,
            f"[{_stamp()}] engine exited; restart {self.engine_restart_s:.0f}s",
        )
        return readiness

    def run_forever(self) -> None:
        """The script's outer loop: prepare, start the sidecar, restart the engine until stopped."""
        self.prepare()
        self.start_sidecar()
        while not self._stop.is_set():
            self.run_once()
            if self._stop.is_set():
                break
            self._sleep(self.engine_restart_s)
        self._raise_open_sidecar()

    def stop(self) -> None:
        self._stop.set()

    # -- helpers -----------------------------------------------------------------
    @staticmethod
    def _append(path: Path, line: str) -> None:
        with os.fdopen(open_private_log(path), "a") as handle:
            handle.write(line + "\n")
