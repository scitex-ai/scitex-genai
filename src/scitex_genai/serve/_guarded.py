"""Do the engine and its sidecar really ask for their keys?

The engine is asked before anybody else can reach it; the sidecar as soon as it answers, because it passes requests
on with the engine's key.
"""

from __future__ import annotations

import http.client
from collections.abc import Callable
from urllib.parse import urlsplit

#: Routes of vLLM and SGLang that run the model or show what is served.
ASKED = (
    ("GET", "/v1/models"),
    ("POST", "/tokenize"),
    ("POST", "/invocations"),
    ("POST", "/generate"),
)
#: The sidecar has both of these routes, so only a refusal will do.
SIDECAR_ASKED = (("GET", "/v1/models"), ("POST", "/v1/chat/completions"))
REFUSED = frozenset({401, 403})
#: Refused, or no such route.
CLOSED = frozenset({401, 403, 404, 405})
#: ``(method, url, key or None) -> status``; 0 when there was no answer.
HttpStatus = Callable[[str, str, "str | None"], int]


#: ``scitex-genai-serve <key>`` ends with this when it refused the engine. Not 1 (any other failure), not 2 (a wrong
#: call), and not a code of bash or of a signal (126 and above).
EXIT_REFUSED = 78


class EngineRefusedError(RuntimeError):
    """The engine must not be served and everything has been stopped. Starting it again unchanged is no use."""


class EngineOpenError(EngineRefusedError):
    """The engine or its sidecar does not ask for its key; everything has been stopped."""


def http_status(method: str, url: str, key: str | None, timeout_s: float = 30.0) -> int:
    """One request, straight to the engine: no proxy and no redirect may see the key."""
    parts = urlsplit(url)
    connection = http.client.HTTPConnection(
        parts.hostname, parts.port, timeout=timeout_s
    )
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    body = b"{}" if method == "POST" else None
    try:
        connection.request(method, parts.path, body=body, headers=headers)
        return connection.getresponse().status
    except (OSError, http.client.HTTPException):
        return 0
    finally:
        connection.close()


def what_is_wrong(
    base_url: str,
    key: str,
    *,
    sleep: Callable[[float], None],
    status: HttpStatus = http_status,
    attempts: int = 5,
    pause_s: float = 3.0,
) -> str:
    """Nothing if the routes are closed without the key and the key opens the engine; else what is wrong."""

    def settled(method: str, path: str, given: str | None) -> int:
        """Ask again while there is no answer or a 5xx: an engine may still be settling."""
        code = 0
        for _ in range(attempts):
            code = status(method, base_url + path, given)
            if 0 < code < 500:
                break
            sleep(pause_s)
        return code

    for method, path in ASKED:
        code = settled(method, path, None)
        if code not in CLOSED:
            return f"{method} {path} without a key gave {code or 'no answer'}, expected 401"
    code = settled("GET", "/v1/models", key)
    if code != 200:
        return f"GET /v1/models with the key gave {code or 'no answer'}, expected 200"
    return ""


#: What a sidecar said when it was asked without a key.
SILENT = "silent"  # no answer: not up yet, or gone
UNSETTLED = "unsettled"  # a 5xx: up, but it has not said yet whether it refuses
CLOSED_TO_ALL = "closed"
OPEN = "open"


def ask_sidecar(base_url: str, status: HttpStatus = http_status) -> tuple[str, str]:
    """One round of questions without a key: a state from above, and the answer that decided it."""
    for method, path in SIDECAR_ASKED:
        code = status(method, base_url + path, None)
        said = f"{method} {path} without a key gave {code}, expected 401"
        if code == 0:
            return SILENT, ""
        if code >= 500:
            return UNSETTLED, said
        if code not in REFUSED:
            return OPEN, said
    return CLOSED_TO_ALL, ""
