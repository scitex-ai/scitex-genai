"""ASGI middleware for ``vllm serve --middleware require_key.RequireKey``: the engine's key on every route.

vLLM's own key check covers ``/v1/...`` only; other routes, some of which run the model, answer without it. Here
everything but ``GET /health`` needs ``Authorization: Bearer <VLLM_API_KEY>``. Without a key in the environment
nothing is served. Nothing about a refused request is kept.

This file is alone in its folder and uses the standard library only: the folder goes onto the engine's PYTHONPATH,
and the engine's Python need not have scitex-genai.
"""

import hmac
import os

OPEN = {("GET", "/health"), ("HEAD", "/health")}
MIN_KEY_LENGTH = 32


class RequireKey:
    """Wraps the engine's ASGI app; refuses to start without a usable key."""

    def __init__(self, app):
        key = os.environ.get("VLLM_API_KEY", "")
        if len(key) < MIN_KEY_LENGTH:
            raise RuntimeError(
                "RequireKey: VLLM_API_KEY is missing or too short; refusing to serve"
            )
        self.app = app
        self.expected = f"Bearer {key}".encode()

    def allowed(self, scope):
        """True for the health check, and for a request with exactly the right key."""
        if scope["type"] == "http" and (scope["method"], scope["path"]) in OPEN:
            return True
        given = [
            value
            for name, value in scope["headers"]
            if name.lower() == b"authorization"
        ]
        return len(given) == 1 and hmac.compare_digest(given[0], self.expected)

    async def __call__(self, scope, receive, send):
        # "lifespan" is the server's own start and stop, not a request.
        if scope["type"] == "lifespan" or self.allowed(scope):
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            body = b'{"error":"Unauthorized"}'
            headers = [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ]
            await send(
                {"type": "http.response.start", "status": 401, "headers": headers}
            )
            await send({"type": "http.response.body", "body": body})
