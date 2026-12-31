"""An engine that asks for a key gets its own from the gateway, never the caller's."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest
from _waits import MUST_HAPPEN_S

from scitex_genai.gateway._engine_key import (
    EngineKeyError,
    check_key_file,
    engine_headers,
    read_engine_key,
)
from scitex_genai.gateway._errors import UpstreamUnreachable
from scitex_genai.gateway._inference import InferenceBackend, InferenceUpstreamPool
from scitex_genai.gateway._settings import InferenceUpstreamSettings

CALLER = {
    "authorization": "Bearer gateway-key",
    "x-api-key": "gateway-key",
    "x-other": "kept",
}
BODY = (
    b'{"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "Hi"}]}'
)


@pytest.fixture
def key_file(tmp_path):
    path = tmp_path / "engine.key"
    path.write_text("engine-key-1\n")
    return path


def _backend(*members, **options) -> InferenceBackend:
    specs = [
        SimpleNamespace(
            label=label, url=url, token_capacity=100_000, api_key_file=str(key)
        )
        for label, url, key in members
    ]
    return InferenceBackend(InferenceUpstreamPool.from_specs(specs), **options)


async def _post(backend: InferenceBackend) -> None:
    reply = await backend.relay("POST", "/v1/messages", body=BODY, headers=CALLER)
    async for _ in reply.body:
        pass


def test_without_a_key_file_the_headers_stay_as_they_are() -> None:
    # Arrange
    key_file = ""
    # Act
    sent = engine_headers(CALLER, key_file)
    # Assert
    assert sent == CALLER


def test_with_a_key_file_no_credential_of_the_caller_is_left(key_file) -> None:
    # Arrange
    mixed_case = {"Authorization": "Bearer a", "X-Api-Key": "b", "x-other": "kept"}
    # Act
    sent = engine_headers(mixed_case, str(key_file))
    # Assert
    assert sent == {"x-other": "kept", "authorization": "Bearer engine-key-1"}


@pytest.mark.parametrize("content", ["", " \n", "two words", "two\nlines", "schlüssel"])
def test_a_file_that_does_not_hold_one_key_is_refused(tmp_path, content) -> None:
    # Arrange
    path = tmp_path / "bad.key"
    path.write_text(content, encoding="utf-8")
    # Act
    # Assert
    with pytest.raises(EngineKeyError, match="exactly one key"):
        read_engine_key(str(path))


def test_the_error_never_shows_the_content_of_the_file(tmp_path) -> None:
    # Arrange
    path = tmp_path / "bad.key"
    path.write_text("half-a-secret and-more")
    # Act
    try:
        shown = read_engine_key(str(path))
    except EngineKeyError as exc:
        shown = str(exc)
    # Assert
    assert "secret" not in shown


def test_a_relative_key_file_is_refused() -> None:
    # Arrange
    value = "keys/engine.key"
    # Act
    # Assert
    with pytest.raises(ValueError, match="absolute"):
        check_key_file(value)


def test_a_configured_entry_expands_the_home_folder() -> None:
    # Arrange
    entry = {
        "label": "a",
        "url": "http://127.0.0.1:1",
        "token_capacity": 1,
        "api_key_file": "~/engine.key",
    }
    # Act
    parsed = InferenceUpstreamSettings.from_mapping(entry)
    # Assert
    assert parsed.api_key_file.startswith("/")


def test_an_entry_without_a_key_file_stays_valid() -> None:
    # Arrange
    entry = {"label": "a", "url": "http://127.0.0.1:1", "token_capacity": 1}
    # Act
    parsed = InferenceUpstreamSettings.from_mapping(entry)
    # Assert
    assert parsed.api_key_file == ""


@pytest.mark.asyncio
async def test_a_request_reaches_the_engine_with_the_engines_key(
    upstream_factory, key_file
) -> None:
    # Arrange
    engine = upstream_factory()
    backend = _backend(("a", engine.url, key_file))
    # Act
    await _post(backend)
    # Assert
    got = engine.requests[0]["headers"]
    assert (got["authorization"], "x-api-key" in got) == ("Bearer engine-key-1", False)


@pytest.mark.asyncio
async def test_a_key_changed_in_place_is_used_at_once(
    upstream_factory, key_file
) -> None:
    # Arrange
    engine = upstream_factory()
    backend = _backend(("a", engine.url, key_file))
    await _post(backend)
    # Act
    key_file.write_text("engine-key-2")
    await _post(backend)
    # Assert
    assert engine.requests[1]["headers"]["authorization"] == "Bearer engine-key-2"


@pytest.mark.asyncio
async def test_model_lists_are_asked_with_the_engines_key(
    upstream_factory, key_file
) -> None:
    # Arrange
    engine = upstream_factory()
    backend = _backend(("a", engine.url, key_file))
    # Act
    await backend.relay("GET", "/v1/models", body=None, headers=CALLER)
    # Assert
    assert engine.requests[0]["headers"]["authorization"] == "Bearer engine-key-1"


@pytest.mark.asyncio
async def test_a_request_is_cancelled_with_the_engines_key(
    upstream_factory, key_file
) -> None:
    # Arrange
    engine = upstream_factory()
    backend = _backend(("a", engine.url, key_file))
    # Act
    done = await backend._abort_request(
        backend.pool.upstreams[0], "rid-1", headers=CALLER
    )
    # Assert
    assert (done, engine.requests[0]["headers"]["authorization"]) == (
        True,
        "Bearer engine-key-1",
    )


@pytest.mark.asyncio
async def test_metrics_are_asked_with_the_engines_key(
    upstream_factory, key_file
) -> None:
    # Arrange
    engine, asked = upstream_factory(), []

    async def probe(url, timeout_s, headers=None):
        asked.append(headers)
        raise RuntimeError("only the headers matter here")

    backend = _backend(("a", engine.url, key_file))
    backend._scheduler_probe = probe
    # Act
    await backend.refresh_backend_scheduler("a")
    # Assert
    assert asked == [{"authorization": "Bearer engine-key-1"}]


@pytest.mark.asyncio
async def test_a_missing_key_file_does_not_break_the_metrics_probe(
    upstream_factory, tmp_path
) -> None:
    # Arrange
    backend = _backend(("a", upstream_factory().url, tmp_path / "missing.key"))
    # Act
    outcome = await backend.refresh_backend_scheduler("a")
    # Assert
    assert outcome is None


@pytest.mark.asyncio
async def test_a_missing_key_file_names_the_reason_to_the_caller(
    upstream_factory, tmp_path
) -> None:
    # Arrange
    engine = upstream_factory()
    backend = _backend(("a", engine.url, tmp_path / "missing.key"), wait_for_home_s=0.0)
    # Act
    # Assert
    with pytest.raises(UpstreamUnreachable, match="EngineKeyUnusable"):
        await _post(backend)


@pytest.mark.asyncio
async def test_with_a_missing_key_file_nothing_reaches_the_engine(
    upstream_factory, tmp_path
) -> None:
    # Arrange
    engine = upstream_factory()
    backend = _backend(("a", engine.url, tmp_path / "missing.key"), wait_for_home_s=0.0)
    # Act
    with contextlib.suppress(UpstreamUnreachable):
        await _post(backend)
    # Assert
    assert engine.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("file_name", "expected"),
    [
        ("right.key", (True, "responded")),
        ("wrong.key", (False, "http_status_401")),
        ("missing.key", (False, "EngineKeyUnusable")),
    ],
    ids=["right_key", "wrong_key", "no_file"],
)
async def test_the_health_probe_shows_whether_the_key_opens_the_engine(
    upstream_factory, tmp_path, file_name, expected
) -> None:
    # Arrange
    engine = upstream_factory(required_key="engine-key-1")
    (tmp_path / "right.key").write_text("engine-key-1")
    (tmp_path / "wrong.key").write_text("another-key")
    backend = _backend(
        ("a", engine.url, tmp_path / file_name), health_probe_timeout_s=MUST_HAPPEN_S
    )
    # Act
    observed = (await backend.probe_upstreams())[0]
    # Assert
    assert (observed.reachable, observed.reason) == expected


@pytest.mark.asyncio
async def test_an_engine_with_a_key_is_unreachable_for_an_entry_without_one(
    upstream_factory,
) -> None:
    # Arrange
    engine = upstream_factory(required_key="engine-key-1")
    backend = _backend(("a", engine.url, ""), health_probe_timeout_s=MUST_HAPPEN_S)
    # Act
    observed = (await backend.probe_upstreams())[0]
    # Assert
    assert (observed.reachable, observed.reason) == (False, "http_status_401")


@pytest.mark.asyncio
async def test_each_engine_gets_only_its_own_key(
    upstream_factory, key_file, tmp_path
) -> None:
    # Arrange
    other = tmp_path / "other.key"
    other.write_text("engine-key-b")
    first, second = upstream_factory(), upstream_factory()
    backend = _backend(("a", first.url, key_file), ("b", second.url, other))
    # Act
    for member in backend.pool.upstreams:
        await backend._abort_request(member, "rid", headers=CALLER)
    # Assert
    keys = [e.requests[0]["headers"]["authorization"] for e in (first, second)]
    assert keys == ["Bearer engine-key-1", "Bearer engine-key-b"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "path", "body"),
    [("POST", "/v1/messages", BODY), ("GET", "/v1/models", None)],
    ids=["request", "model_list"],
)
async def test_a_caller_is_not_told_that_its_own_key_is_wrong(
    upstream_factory, tmp_path, method, path, body
) -> None:
    # Arrange
    engine = upstream_factory(required_key="engine-key-1")
    wrong = tmp_path / "wrong.key"
    wrong.write_text("another-key")
    backend = _backend(("a", engine.url, wrong))
    # Act
    reply = await backend.relay(method, path, body=body, headers=CALLER)
    # Assert
    assert (
        reply.status_code,
        reply.feedback_headers.get("x-scitex-upstream-error"),
    ) == (
        502,
        "engine-refused-gateway-key",
    )


@pytest.mark.asyncio
async def test_without_a_key_file_a_401_is_passed_on_as_before(
    upstream_factory,
) -> None:
    # Arrange
    engine = upstream_factory(status=401)
    backend = _backend(("a", engine.url, ""))
    # Act
    reply = await backend.relay("POST", "/v1/messages", body=BODY, headers=CALLER)
    # Assert
    assert reply.status_code == 401
