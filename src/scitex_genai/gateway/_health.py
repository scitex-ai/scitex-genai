"""Bounded, content-free reachability probes for inference upstreams."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit, urlunsplit

DEFAULT_HEALTH_PROBE_TIMEOUT_S = 1.0
LOCAL_INFERENCE_HEALTH_PATH = "/v1/models"
#: Reason reported for an engine whose key file is missing or does not hold one key.
ENGINE_KEY_UNUSABLE = "EngineKeyUnusable"
#: Reason reported when nothing listens at the engine's address any more.
CONNECTION_REFUSED = "connection_refused"


@dataclass(frozen=True)
class UpstreamReachability:
    """One observed upstream-health result, safe to expose from ``/health``."""

    reachable: bool
    reason: str
    latency_ms: float
    checked_at: str
    http_status: int | None = None
    ready: bool | None = None
    consecutive_failures: int = 0

    @property
    def readiness(self) -> bool:
        """Effective readiness after the gateway's failure hysteresis."""
        return self.reachable if self.ready is None else self.ready

    def as_dict(self) -> dict[str, Any]:
        """Return the stable JSON shape used by the gateway health endpoint."""
        return asdict(self)


def public_upstream_url(url: str) -> str:
    """Remove credentials, query strings, and fragments from a reported URL."""
    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname or ""
        if ":" in hostname and not hostname.startswith("["):
            hostname = f"[{hostname}]"
        netloc = hostname
        if parsed.port is not None:
            netloc = f"{netloc}:{parsed.port}"
        return urlunsplit((parsed.scheme, netloc, parsed.path.rstrip("/"), "", ""))
    except ValueError:
        return "<invalid-upstream-url>"


def _checked_at() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _is_connection_refused(exc: BaseException) -> bool:
    current: BaseException | None = exc
    while current is not None:
        if isinstance(current, ConnectionRefusedError):
            return True
        if isinstance(current, OSError) and current.errno == errno.ECONNREFUSED:
            return True
        current = current.__cause__ or current.__context__
    return False


async def probe_upstream(
    base_url: str,
    *,
    path: str = LOCAL_INFERENCE_HEALTH_PATH,
    timeout_s: float = DEFAULT_HEALTH_PROBE_TIMEOUT_S,
    headers: Mapping[str, str] | None = None,
    transport: Any = None,
    monotonic: Callable[[], float] = time.monotonic,
    client: Any = None,
) -> UpstreamReachability:
    """Probe the local inference control plane without consuming a response body.

    ``client`` is a shared client, which stays open; without one, a client is made for this call.
    """
    try:
        import httpx
    except ImportError as exc:
        raise RuntimeError(
            "Gateway health probes require scitex-genai[gateway]"
        ) from exc

    started = monotonic()
    try:
        async with (
            contextlib.nullcontext(client)
            if client is not None
            else httpx.AsyncClient(transport=transport)
        ) as asking:
            async with asking.stream(
                "GET",
                f"{base_url.rstrip('/')}{path}",
                headers=headers,
                timeout=timeout_s,
                follow_redirects=False,
            ) as response:
                status_code = response.status_code
        latency_ms = round((monotonic() - started) * 1_000, 1)
        reachable = 200 <= status_code < 300
        return UpstreamReachability(
            reachable=reachable,
            reason="responded" if reachable else f"http_status_{status_code}",
            latency_ms=latency_ms,
            checked_at=_checked_at(),
            http_status=status_code,
        )
    except (asyncio.TimeoutError, httpx.TimeoutException):
        reason = "timeout"
    except httpx.ConnectError as exc:
        reason = (
            CONNECTION_REFUSED if _is_connection_refused(exc) else "connection_error"
        )
    except httpx.InvalidURL:
        reason = "invalid_url"
    except httpx.TransportError:
        reason = "transport_error"
    return UpstreamReachability(
        reachable=False,
        reason=reason,
        latency_ms=round((monotonic() - started) * 1_000, 1),
        checked_at=_checked_at(),
    )


def unusable_key_reachability(
    started: float, *, monotonic: Callable[[], float]
) -> UpstreamReachability:
    """The result for an engine that was not asked because its key file cannot be used."""
    return UpstreamReachability(
        reachable=False,
        reason=ENGINE_KEY_UNUSABLE,
        latency_ms=round((monotonic() - started) * 1_000, 1),
        checked_at=_checked_at(),
    )


def timed_out_reachability(started: float, *, monotonic: Callable[[], float]) -> UpstreamReachability:
    """Build the same safe timeout result for an outer end-to-end deadline."""
    return UpstreamReachability(
        reachable=False,
        reason="timeout",
        latency_ms=round((monotonic() - started) * 1_000, 1),
        checked_at=_checked_at(),
    )
