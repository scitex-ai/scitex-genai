"""The HTTP clients of the relay: one for all ``http://`` addresses, one for all ``https://`` ones.

A client of its own for every request reads the CA certificates each time, about 10 ms in which the event loop does
nothing else, and the first one also loads about a hundred modules. Shared clients do both once, when the gateway
starts. Everything a request could notice stays as it was with a client of its own:

- No idle connection is kept. An engine that was restarted, or a tunnel that broke, can leave none behind that takes
  the next request with it; a generation cannot simply be sent a second time.
- No limit on requests at once; the pool decides about admission.
- No cookie is remembered, so none goes from one engine to another. Keys are given with each request.
- Redirects are not followed. Proxy settings of the environment are used; they are read when a client is made.
- Every request brings its own time limit.

The client for ``http://`` knows no CA. It would refuse an ``https://`` address, not skip the check.
"""

from __future__ import annotations

import http.cookiejar
import ssl
from collections.abc import Iterable
from typing import Any


def _kind(url: str) -> str:
    return "https" if url.lower().startswith("https:") else "http"


def _new_client(kind: str) -> Any:
    try:
        import httpx
    except ImportError as exc:
        raise RuntimeError("Inference relay requires scitex-genai[gateway]") from exc
    no_cookies = http.cookiejar.DefaultCookiePolicy(allowed_domains=[])
    return httpx.AsyncClient(
        verify=True if kind == "https" else ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
        cookies=http.cookiejar.CookieJar(no_cookies),
        follow_redirects=False,
        limits=httpx.Limits(max_connections=None, max_keepalive_connections=0),
    )


class HttpClients:
    """Makes each client when it is first needed, or at the start with :meth:`open`."""

    def __init__(self) -> None:
        self._clients: dict[str, Any] = {}

    def client_for(self, url: str) -> Any:
        """The shared client for this kind of address. Give each request its ``timeout``."""
        kind = _kind(url)
        if kind not in self._clients:
            self._clients[kind] = _new_client(kind)
        return self._clients[kind]

    def exchange(self, url: str, timeout_s: float) -> Exchange:
        """One request to ``url`` that can be ended on its own."""
        return Exchange(self.client_for(url), timeout_s)

    async def open(self, urls: Iterable[str]) -> None:
        """Make the clients for ``urls`` and load what they connect with, before the first request."""
        for url in urls:
            self.client_for(url)
        import anyio.lowlevel  # comes with httpx, which connects through it

        await anyio.lowlevel.checkpoint()

    async def close(self) -> None:
        """End every connection. Only when no request is running any more."""
        clients = tuple(self._clients.values())
        self._clients.clear()
        for client in clients:
            await client.aclose()


class Exchange:
    """One request on a shared client. ``aclose`` ends this request's connection and no other."""

    def __init__(self, client: Any, timeout_s: float) -> None:
        self._client = client
        self._timeout_s = timeout_s
        self._response: Any = None

    def build_request(self, method: str, url: str, **options: Any) -> Any:
        return self._client.build_request(
            method, url, timeout=self._timeout_s, **options
        )

    async def send(self, request: Any, *, stream: bool) -> Any:
        self._response = await self._client.send(request, stream=stream)
        return self._response

    async def aclose(self) -> None:
        if self._response is not None:
            await self._response.aclose()
