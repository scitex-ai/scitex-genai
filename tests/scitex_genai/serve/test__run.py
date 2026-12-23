"""The runner drives the script's three loops -- proven with process doubles on real dirs.

No mocks (PA-306): ``popen``, ``sleep``, ``clock``, ``http_get``, ``selftest``
and ``log`` are the runner's own parameters; the doubles below record what they were
asked and answer deterministically. Every path is under ``tmp_path``.
"""

from __future__ import annotations

import itertools
import threading
from pathlib import Path

from _waits import HOLD_S, MUST_HAPPEN_S

from scitex_genai.serve._conf import EngineConf
from scitex_genai.serve._ready import FAILED, READY
from scitex_genai.serve._render import render
from scitex_genai.serve._run import EngineRunner
from scitex_genai.serve._settings import ServeSettings

KEY = "k" * 64
SIDECAR_KEY = "s" * 64


class _Proc:
    """A child that is alive for ``alive_polls`` polls, then exits with ``rc``."""

    def __init__(self, alive_polls: int, rc: int = 0) -> None:
        self.alive_polls = alive_polls
        self.rc = rc
        self.polls = 0

    def poll(self):
        self.polls += 1
        return None if self.polls <= self.alive_polls else self.rc

    def wait(self, timeout: float | None = None) -> int:
        return self.rc

    def terminate(self) -> None:
        self.alive_polls = 0


class _Spawner:
    """Records every spawn; hands out engine procs per the script, others exit at once."""

    def __init__(self, engine_alive_polls: int = 10**6) -> None:
        self.calls: list[tuple[list[str], dict[str, str]]] = []
        self.engine_alive_polls = engine_alive_polls

    def __call__(self, argv, stdout, stderr, env):
        self.calls.append((list(argv), dict(env)))
        if argv[1:2] == ["serve"]:
            return _Proc(self.engine_alive_polls)
        return _Proc(0)

    def argvs(self, word: str) -> list[list[str]]:
        return [argv for argv, _ in self.calls if word in argv[0]]


class _Lasting(_Proc):
    """A child that lives until its event is set (or it is terminated)."""

    def __init__(self, end: threading.Event) -> None:
        super().__init__(0)
        self.end = end

    def poll(self):
        return self.rc if self.end.is_set() else None

    def wait(self, timeout: float | None = None) -> int:
        self.end.wait(timeout=HOLD_S)
        return self.rc

    def terminate(self) -> None:
        self.end.set()


class _Lifetimes:
    """Engines that exit once a tunnel is open; tunnels that live until somebody ends them. Keeps the order."""

    def __init__(self) -> None:
        self.order: list[str] = []
        self.calls: list[tuple[list[str], dict[str, str]]] = []
        self.tunnels: list[_Lasting] = []
        self.engine_end = threading.Event()

    def __call__(self, argv, stdout, stderr, env):
        self.calls.append((list(argv), dict(env)))
        if argv[1:2] == ["serve"]:
            self.order.append("engine")
            self.engine_end = threading.Event()
            return _Lasting(self.engine_end)
        self.order.append("tunnel")
        self.tunnels.append(_Lasting(threading.Event()))
        self.engine_end.set()
        return self.tunnels[-1]

    def check(self, method: str, url: str, key: str | None) -> int:
        self.order.append("check")
        return _asks_for_its_key(method, url, key)

    def selftest(self, *args, **options) -> dict:
        self.order.append("self-test")
        return _answers_well(*args, **options)


def _answers_well(base: str, key: str, **options) -> dict:
    """The report of an engine that passes; the real test runs in ``test__run_selftest``."""
    passed = {"ok": True, "status": "passed"}
    return {"ok": True, "chat": passed, "tool_call": passed, "concurrency": passed}


def _asks_for_its_key(method: str, url: str, key: str | None) -> int:
    """An engine as it should be: closed without the key, open with it."""
    return {None: 401, KEY: 200}.get(key, 401)


def _key_file(tmp_path: Path, name: str = "engine.key", key: str = KEY) -> Path:
    path = tmp_path / name
    path.write_text(key + "\n")
    path.chmod(0o600)
    return path


def _launch(tmp_path: Path, **conf_fields):
    settings = ServeSettings(
        base=tmp_path / "base",
        logs=tmp_path / "logs",
        cache_root=tmp_path / "cache",
        vllm_bin=tmp_path / "venv" / "bin" / "vllm",
        litellm_bin=tmp_path / "venv" / "bin" / "litellm",
        bastion="bastion.example.org",
        bastion_user="me",
        litellm_master_key_file=_key_file(tmp_path, "litellm.key", SIDECAR_KEY),
    )
    conf = EngineConf(
        key="model-a",
        model_path=tmp_path / "weights",
        served_name="model-a",
        api_key_file=_key_file(tmp_path),
        vllm_port=8768,
        litellm_port=4003,
        tunnel_port=18773,
        max_model_len=1024,
        **conf_fields,
    )
    return render(
        settings, conf, {"PATH": "/usr/bin", "HOME": str(tmp_path / "realhome")}
    )


def _sglang_launch(tmp_path: Path):
    settings = ServeSettings(
        base=tmp_path / "base",
        logs=tmp_path / "logs",
        cache_root=tmp_path / "cache",
        vllm_bin=tmp_path / "venv" / "bin" / "vllm",
        litellm_bin=tmp_path / "venv" / "bin" / "litellm",
        bastion="bastion.example.org",
        bastion_user="me",
        litellm_master_key_file=_key_file(tmp_path, "litellm.key", SIDECAR_KEY),
    )
    conf = EngineConf(
        key="model-sglang",
        model_path=tmp_path / "weights",
        served_name="model-sglang",
        api_key_file=_key_file(tmp_path),
        vllm_port=8768,
        litellm_port=4003,
        tunnel_port=18773,
        max_model_len=1024,
        engine="sglang",
        sglang_image=tmp_path / "sglang.sif",
    )
    return render(settings, conf, {"PATH": "/usr/bin"})


def _runner(
    tmp_path: Path,
    spawner: _Spawner,
    *,
    health_after: int = 1,
    stop_after_starts: int = 1,
    http_status=_asks_for_its_key,
    selftest=_answers_well,
):
    lines: list[str] = []
    probes = {"n": 0}

    def http_get(url: str) -> bool:
        probes["n"] += 1
        return probes["n"] > health_after

    runner = EngineRunner(
        _launch(tmp_path),
        popen=spawner,
        sleep=lambda s: (
            runner.stop() if runner.engine_starts >= stop_after_starts else None
        ),
        clock=lambda: float(probes["n"]),
        http_get=http_get,
        http_status=http_status,
        selftest=selftest,
        log=lines.append,
        idle_limit_s=3,
        poll_s=1,
    )
    runner.prepare()
    return runner, lines


def test_prepare_writes_the_sidecar_config(tmp_path: Path):
    # Arrange
    launch = _launch(tmp_path)
    runner = EngineRunner(launch, popen=_Spawner())

    # Act
    runner.prepare()

    # Assert
    assert Path(launch.litellm_config_path).read_text() == launch.litellm_config_text


def test_prepare_creates_every_cache_directory(tmp_path: Path):
    # Arrange
    launch = _launch(tmp_path)
    runner = EngineRunner(launch, popen=_Spawner())

    # Act
    runner.prepare()

    # Assert
    assert all(
        Path(launch.env[name]).is_dir()
        for name in ("HF_HOME", "VLLM_CACHE_ROOT", "FLASHINFER_WORKSPACE_BASE")
    )


def test_prepare_creates_and_checks_engine_writable_directories(tmp_path: Path):
    # Arrange
    launch = _launch(tmp_path)
    storage = tmp_path / "persistent-hicache"
    launch = type(launch)(**{**launch.__dict__, "writable_dirs": (storage,)})

    # Act
    EngineRunner(launch, popen=_Spawner()).prepare()

    # Assert
    assert (
        storage.is_dir(),
        (storage / ".scitex-genai-write-probe").exists(),
    ) == (True, False)


def test_prepare_runs_sglang_capability_preflight(tmp_path: Path):
    # Arrange
    spawner = _Spawner()
    launch = _sglang_launch(tmp_path)

    # Act
    EngineRunner(launch, popen=spawner).prepare()

    # Assert
    assert spawner.calls[0][0] == list(launch.engine_preflight_argv)


def test_prepare_refuses_an_incompatible_sglang_image(tmp_path: Path):
    # Arrange
    class FailingSpawner:
        def __call__(self, argv, stdout, stderr, env):
            return _Proc(0, rc=1)

    runner = EngineRunner(_sglang_launch(tmp_path), popen=FailingSpawner())

    # Act
    try:
        runner.prepare()
    except RuntimeError as exc:
        error = str(exc)
    else:
        error = ""

    # Assert
    assert "capability validation failed; refusing to start" in error


def test_run_once_is_ready_when_health_answers(tmp_path: Path):
    # Arrange
    runner, _ = _runner(tmp_path, _Spawner())

    # Act
    readiness = runner.run_once()

    # Assert
    assert readiness.state == READY


def test_the_engine_runs_under_the_engine_env(tmp_path: Path):
    # Arrange
    spawner = _Spawner()
    runner, _ = _runner(tmp_path, spawner)

    # Act
    runner.run_once()
    engine_env = next(env for argv, env in spawner.calls if argv[1:2] == ["serve"])

    # Assert
    assert engine_env["HOME"] == str(tmp_path / "cache" / "model-a-cache" / "home")


def test_the_tunnel_opens_on_first_health_under_the_real_home(tmp_path: Path):
    # Arrange
    spawner = _Lifetimes()
    runner, _ = _runner(tmp_path, spawner, health_after=0)

    # Act
    runner.run_once()
    runner.stop()
    tunnel_env = next(env for argv, env in spawner.calls if argv[0] == "ssh")

    # Assert
    assert tunnel_env["HOME"] == str(tmp_path / "realhome")


def test_the_tunnel_is_closed_when_the_engine_exits(tmp_path: Path):
    # Arrange
    spawner = _Lifetimes()
    runner, _ = _runner(tmp_path, spawner, stop_after_starts=99)

    # Act
    runner.run_once()
    runner.stop()

    # Assert
    assert [tunnel.end.is_set() for tunnel in spawner.tunnels] == [True]


def test_after_a_restart_both_checks_come_before_the_tunnel_again(tmp_path: Path):
    # Arrange
    spawner = _Lifetimes()
    runner, _ = _runner(
        tmp_path,
        spawner,
        stop_after_starts=99,
        http_status=spawner.check,
        selftest=spawner.selftest,
    )

    # Act
    runner.run_once()
    runner.run_once()
    runner.stop()

    # Assert
    steps = [step for step, _ in itertools.groupby(spawner.order)]
    assert steps == ["engine", "check", "self-test", "tunnel"] * 2


def test_a_ready_engine_is_announced(tmp_path: Path):
    # Arrange
    runner, lines = _runner(tmp_path, _Spawner())

    # Act
    runner.run_once()

    # Assert
    assert any(line.startswith("[serve] === READY: model-a") for line in lines)


def test_an_engine_that_exits_is_failed_and_opens_no_tunnel(tmp_path: Path):
    # Arrange
    runner, _ = _runner(tmp_path, _Spawner(engine_alive_polls=0), health_after=10**6)

    # Act
    readiness = runner.run_once()

    # Assert
    assert (readiness.state, runner.tunnel_started) == (FAILED, False)


def test_run_forever_restarts_the_engine_until_stopped(tmp_path: Path):
    # Arrange
    spawner = _Spawner()
    runner, _ = _runner(tmp_path, spawner, stop_after_starts=2)

    # Act
    runner.run_forever()

    # Assert
    assert runner.engine_starts == 2


def test_run_forever_starts_the_sidecar(tmp_path: Path):
    # Arrange
    spawner = _Spawner()
    runner, _ = _runner(tmp_path, spawner, stop_after_starts=1)

    # Act
    runner.run_forever()
    runner._sidecar_thread.join(timeout=MUST_HAPPEN_S)

    # Assert
    assert spawner.argvs("litellm")[0][:2] == [
        str(tmp_path / "venv" / "bin" / "litellm"),
        "--config",
    ]


def test_every_sglang_process_start_gets_a_distinct_metrics_generation(
    tmp_path: Path,
):
    # Arrange
    spawner = _Spawner(engine_alive_polls=0)
    generations = iter(("1" * 32, "2" * 32))
    runner = EngineRunner(
        _sglang_launch(tmp_path),
        popen=spawner,
        http_get=lambda url: False,
        engine_generation_factory=lambda: next(generations),
        idle_limit_s=1,
        poll_s=1,
        sleep=lambda seconds: None,
    )
    runner.prepare()

    # Act
    runner.run_once()
    runner.run_once()
    engine_calls = [argv for argv, _ in spawner.calls if "sglang.launch_server" in argv]
    labels = [argv[argv.index("--extra-metric-labels") + 1] for argv in engine_calls]

    # Assert
    assert labels == [
        '{"scitex_engine_generation":"' + "1" * 32 + '"}',
        '{"scitex_engine_generation":"' + "2" * 32 + '"}',
    ]
