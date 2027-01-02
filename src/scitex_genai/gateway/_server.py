"""Authenticated Anthropic-compatible HTTP surface for model backends."""

import asyncio
import hmac
import inspect
import json
import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import scitex_logging as slogging

from ._anthropic import (
    AnthropicStreamTranslator,
    anthropic_to_codex,
    codex_events_to_anthropic,
)
from ._codex import CodexBackend
from ._errors import GatewayError, UpstreamError
from ._errors import openai_error as _openai_error
from ._identity import GatewayIdentity, gateway_identity
from ._inference import InferenceBackend
from ._opencode import OpenCodeBackend
from ._routes._admin import register_admin
from ._routes._context import register_context_check
from ._routes._health import register_health
from ._routes._opencode import register_opencode
from ._secrets import resolve_gateway_key

log = slogging.getLogger(__name__)


def _supported(config: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Leave out the notice period where uvicorn is older than 0.57 (Python 3.10).

    The gateway then still finishes its answers at a stop, but closes connections that
    callers keep open without telling them. Better than not starting at all.
    """
    if (
        "timeout_lame_duck" not in kwargs
        or "timeout_lame_duck" in inspect.signature(config).parameters
    ):
        return kwargs
    log.warning(
        "this uvicorn has no timeout_lame_duck (needs 0.57): at a stop, connections "
        "that callers keep open are closed without notice"
    )
    return {k: v for k, v in kwargs.items() if k != "timeout_lame_duck"}


def _build_uvicorn_server(
    app: Any, *, close_admission_on_shutdown: bool = True, **kwargs: Any
) -> Any:
    """Build uvicorn with inference admission closed before request draining.

    Uvicorn normally waits for active request tasks before running the app's
    lifespan shutdown. Capacity waiters are active tasks, so lifespan alone
    cannot wake them. Closing admission at the start of ``shutdown`` makes
    those waiters return 503 before uvicorn waits, while already admitted
    streams remain request tasks and retain uvicorn's normal graceful drain.
    """
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError("Gateway server requires scitex-genai[gateway]") from exc

    backend = app.state.scitex_backend

    class AdmissionAwareServer(uvicorn.Server):
        async def shutdown(self, sockets=None) -> None:
            if close_admission_on_shutdown and isinstance(backend, InferenceBackend):
                await backend.close()
            await super().shutdown(sockets)

    return AdmissionAwareServer(
        uvicorn.Config(app, **_supported(uvicorn.Config, kwargs))
    )


def run_uvicorn(app: Any, **kwargs: Any) -> None:
    """Run the admission-aware uvicorn server used by the console command."""
    _build_uvicorn_server(app, **kwargs).run()


def _request_token(request: Any) -> str:
    api_key = request.headers.get("x-api-key", "")
    if api_key:
        return api_key
    authorization = request.headers.get("authorization", "")
    return authorization[7:] if authorization.lower().startswith("bearer ") else ""


def _session_id(request: Any, body: dict[str, Any]) -> str:
    for name in ("session_id", "x-session-id"):
        value = request.headers.get(name, "")
        if value:
            return value
    metadata = body.get("metadata")
    if isinstance(metadata, dict) and isinstance(metadata.get("user_id"), str):
        return metadata["user_id"]
    return ""


def _anthropic_error(message: str, error_type: str = "api_error") -> dict[str, Any]:
    return {"type": "error", "error": {"type": error_type, "message": message}}


def _error_for(path: str, message: str, error_type: str, status: int) -> dict[str, Any]:
    if path.startswith("/v1/messages"):
        return _anthropic_error(message, error_type)
    return _openai_error(message, error_type, status)


def _codex_responses_payload(body: dict[str, Any]) -> dict[str, Any]:
    """Normalize public Responses shorthand for the Codex transport."""
    value = body.get("input")
    if isinstance(value, str):
        value = [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": value}],
            }
        ]
    elif isinstance(value, list):
        normalized = []
        for item in value:
            if isinstance(item, dict) and isinstance(item.get("content"), str):
                content_type = (
                    "output_text" if item.get("role") == "assistant" else "input_text"
                )
                item = {
                    **item,
                    "content": [{"type": content_type, "text": item["content"]}],
                }
            normalized.append(item)
        value = normalized
    return {**body, "input": value, "stream": True, "store": False}


def _codex_failure_message(event: dict[str, Any]) -> str:
    """The upstream wording carried by a Codex failure event.

    ``error`` events put the message at the top level, ``response.failed``
    events nest it under ``response.error`` — the same two shapes
    :meth:`~._anthropic.AnthropicStreamTranslator.translate` reads before it
    raises, so a non-streaming Responses client hears the upstream's refusal
    instead of a generic gateway failure.
    """
    message = event.get("message")
    if not message:
        response = event.get("response")
        if isinstance(response, dict):
            error = response.get("error")
            if isinstance(error, dict):
                message = error.get("message")
    return str(message or "Codex response failed")


def _openai_sse_error(exc: GatewayError) -> str:
    """The ``error`` frame an OpenAI-protocol stream carries for a failure.

    An :class:`UpstreamError` knows its own status and error type, and the
    non-streaming branch of the same route relays both, so a stream that
    fails on 401 or 429 must not reach the client as a generic 503.
    """
    if isinstance(exc, UpstreamError):
        error = _openai_error(str(exc), exc.error_type, exc.status_code)
    else:
        error = _openai_error(str(exc), "api_error", 503)
    return f"event: error\ndata: {json.dumps(error, separators=(',', ':'))}\n\n"


def _codex_responses_payload(body: dict[str, Any]) -> dict[str, Any]:
    """Normalize public Responses shorthand into Codex transport input items."""
    value = body.get("input")
    if isinstance(value, str):
        value = [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": value}],
            }
        ]
    elif isinstance(value, list):
        normalized = []
        for item in value:
            if isinstance(item, dict) and isinstance(item.get("content"), str):
                content_type = (
                    "output_text" if item.get("role") == "assistant" else "input_text"
                )
                item = {
                    **item,
                    "content": [{"type": content_type, "text": item["content"]}],
                }
            normalized.append(item)
        value = normalized
    return {**body, "input": value, "stream": True, "store": False}


def create_app(
    backend: CodexBackend | InferenceBackend | OpenCodeBackend,
    *,
    api_key: str | None = None,
    identity: GatewayIdentity | None = None,
    admin_routes: bool = True,
) -> Any:
    """Create the FastAPI app without importing server dependencies at import time.

    Three kinds of backend, one surface. A :class:`CodexBackend` has
    ``/v1/messages`` translated to the Codex Responses protocol and exposes
    ``/v1/responses`` for a client that already speaks it — the public
    Responses shorthand is normalized and the Codex transport's
    ``store=false``, streaming-only requirement is applied, and the body is
    otherwise passed through. An :class:`InferenceBackend` has
    ``/v1/messages`` relayed verbatim (after the system hoist)
    to a pool of inference upstreams that speak BOTH protocols, and
    additionally relays ``POST /v1/chat/completions`` and ``POST
    /v1/responses`` untouched (the OpenAI protocol, for Codex — no hoist, no
    translation) plus ``GET /v1/*`` so ``/v1/models`` and the like reach the
    upstream as they did through the hoist proxy. An :class:`OpenCodeBackend`
    serves ``POST /v1/chat/completions`` by driving a local ``opencode
    serve`` harness (the app identity Zen free SKUs demand) and answering in
    the OpenAI envelope. Authentication, ``/health`` and
    ``/v1/messages/count_tokens`` are the same for all three.

    ``admin_routes=False`` leaves ``/admin/*`` out. One key opens the model and
    these routes, so whoever holds it can also drain the gateway. A gateway whose
    key is given to another service does not need them.
    """
    try:
        from fastapi import FastAPI, Request
        from fastapi.responses import JSONResponse, StreamingResponse
    except ImportError as exc:
        raise RuntimeError("Gateway server requires scitex-genai[gateway]") from exc

    expected_key = api_key or resolve_gateway_key().value
    process_identity = identity or gateway_identity()

    relaying = isinstance(backend, InferenceBackend)
    opencode = isinstance(backend, OpenCodeBackend)

    @asynccontextmanager
    async def lifespan(app: Any) -> AsyncIterator[None]:
        async def poll_usage() -> None:
            while True:
                await backend.refresh_usage()
                await asyncio.sleep(60)

        task = asyncio.create_task(poll_usage())
        try:
            yield
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    @asynccontextmanager
    async def inference_lifespan(app: Any) -> AsyncIterator[None]:
        await backend.open_http()
        try:
            yield
        finally:
            await backend.close()
            await backend.close_http()

    app = FastAPI(
        title="SciTeX GenAI Gateway",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,  # a list of all routes, open without the key
        # An inference pool has no quota to poll; only Codex accounts do.
        lifespan=inference_lifespan if relaying else lifespan,
    )
    app.state.scitex_backend = backend

    def authorized(request: Request) -> bool:
        # As bytes: a str with a non-ASCII character is a TypeError, not a refusal.
        return hmac.compare_digest(
            _request_token(request).encode(), expected_key.encode()
        )

    register_health(
        app, backend, process_identity, opencode=opencode, relaying=relaying
    )
    register_context_check(app, authorized)

    if opencode:
        register_opencode(app, backend, authorized)
        return app

    class RelayedResponse(StreamingResponse):
        """A streamed answer whose clean-up runs to its end when the caller hangs up.

        Starlette sends the body inside a cancel scope. When the caller leaves,
        the scope cancels again at every ``await`` that follows, so a generator
        that awaits anything in its ``finally`` never gets through it: the place
        of the request stayed taken, and every later question of the same
        conversation waited without end. Many callers leave as soon as they read
        ``data: [DONE]``. Here each step of the generator is a task of its own.
        The scope reaches only the waiting for it.
        """

        def __init__(self, content: Any, *args: Any, **kwargs: Any) -> None:
            super().__init__(content, *args, **kwargs)
            self._answer = self.body_iterator
            self._step: asyncio.Future[Any] | None = None
            self.body_iterator = self._steps()

        async def _steps(self) -> AsyncIterator[Any]:
            while True:
                self._step = asyncio.ensure_future(self._answer.__anext__())
                try:
                    piece = await asyncio.shield(self._step)
                except StopAsyncIteration:
                    return
                yield piece

        async def _end(self) -> None:
            if self._step is not None:
                self._step.cancel()  # once; nothing happens if it is done
                await asyncio.gather(self._step, return_exceptions=True)
            await self._answer.aclose()

        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            try:
                await super().__call__(scope, receive, send)
            finally:
                closing = asyncio.ensure_future(self._end())
                closings.add(closing)
                closing.add_done_callback(closings.discard)
                await asyncio.shield(closing)

    closings: set[Any] = set()  # kept until done: a task nobody holds may vanish

    if relaying:
        if admin_routes:
            register_admin(app, backend, authorized, process_identity)

        async def relay(request: Request) -> Any:
            path = request.url.path
            if not authorized(request):
                return JSONResponse(
                    _error_for(path, "Invalid API key", "authentication_error", 401),
                    401,
                )
            # The query string travels with the path: Claude Code posts to
            # ``/v1/messages?beta=true`` and the upstream sees exactly that.
            target = path
            if request.url.query:
                target = f"{target}?{request.url.query}"
            body = await request.body()
            try:
                relayed = await backend.relay(
                    request.method,
                    target,
                    body=body or None,
                    headers=request.headers,
                    client_disconnected=request.is_disconnected,
                )
            except UpstreamError as exc:
                retry_after_s = getattr(exc, "retry_after_s", None)
                return JSONResponse(
                    _error_for(path, str(exc), exc.error_type, exc.status_code),
                    exc.status_code,
                    headers=(
                        None
                        if retry_after_s is None
                        else {"retry-after": str(math.ceil(retry_after_s))}
                    ),
                )
            return RelayedResponse(
                relayed.body,
                status_code=relayed.status_code,
                media_type=relayed.content_type,
                headers=relayed.feedback_headers,
            )

        @app.post("/v1/messages")
        async def relay_messages(request: Request) -> Any:
            return await relay(request)

        # The OpenAI protocol, for Codex (2026-09-05). vLLM serves both
        # routes natively, so the body passes through untouched — no
        # translation, and no hoist (see ``_inference.hoists_on``). Explicit
        # routes rather than a POST catch-all: every other POST path stays a
        # 405 on purpose.
        @app.post("/v1/chat/completions")
        async def relay_chat_completions(request: Request) -> Any:
            return await relay(request)

        @app.post("/v1/responses")
        async def relay_responses(request: Request) -> Any:
            return await relay(request)

        @app.get("/v1/{path:path}")
        async def relay_get(request: Request, path: str) -> Any:
            models_payload = getattr(backend, "models_payload", None)
            if path == "models" and models_payload is not None:
                if not authorized(request):
                    return JSONResponse(
                        _openai_error("Invalid API key", "authentication_error", 401),
                        401,
                    )
                return JSONResponse(models_payload())
            return await relay(request)

        return app

    @app.post("/v1/responses")
    async def responses(request: Request) -> Any:
        if not authorized(request):
            return JSONResponse(
                _openai_error("Invalid API key", "authentication_error", 401),
                401,
            )
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise GatewayError("Request body must be a JSON object")
            if not isinstance(body.get("model"), str) or not body["model"]:
                raise GatewayError("Responses request requires a model")
            if "input" not in body:
                raise GatewayError("Responses request requires input")
            requested_stream = body.get("stream") is True
            payload = _codex_responses_payload(body)
            session_id = _session_id(request, body)
        except (ValueError, GatewayError) as exc:
            return JSONResponse(
                _openai_error(str(exc), "invalid_request_error", 400), 400
            )

        if requested_stream:

            async def stream_response() -> AsyncIterator[str]:
                try:
                    async for event in backend.stream(payload, session_id=session_id):
                        event_type = str(event.get("type", "message"))
                        data = json.dumps(event, separators=(",", ":"))
                        yield f"event: {event_type}\ndata: {data}\n\n"
                except GatewayError as exc:
                    yield _openai_sse_error(exc)

            return StreamingResponse(stream_response(), media_type="text/event-stream")

        try:
            completed = None
            async for event in backend.stream(payload, session_id=session_id):
                event_type = event.get("type")
                if event_type == "response.completed":
                    candidate = event.get("response")
                    if isinstance(candidate, dict):
                        completed = candidate
                elif event_type in {"response.failed", "error"}:
                    raise GatewayError(_codex_failure_message(event))
            if completed is None:
                raise GatewayError("Codex response ended without response.completed")
            return completed
        except UpstreamError as exc:
            return JSONResponse(
                _openai_error(str(exc), exc.error_type, exc.status_code),
                exc.status_code,
            )
        except GatewayError as exc:
            return JSONResponse(_openai_error(str(exc), "api_error", 503), 503)

    @app.post("/v1/messages")
    async def messages(request: Request) -> Any:
        if not authorized(request):
            return JSONResponse(
                _anthropic_error("Invalid API key", "authentication_error"), 401
            )
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise GatewayError("Request body must be a JSON object")
            session_id = _session_id(request, body)
            payload = anthropic_to_codex(body, session_id=session_id)
        except (ValueError, GatewayError) as exc:
            return JSONResponse(
                _anthropic_error(str(exc), "invalid_request_error"), 400
            )

        if body.get("stream") is True:

            async def stream_response() -> AsyncIterator[str]:
                translator = AnthropicStreamTranslator(str(body["model"]))
                try:
                    async for event in backend.stream(payload, session_id=session_id):
                        for chunk in translator.translate(event):
                            yield chunk
                except GatewayError as exc:
                    yield f"event: error\ndata: {json.dumps(_anthropic_error(str(exc)))}\n\n"

            return StreamingResponse(stream_response(), media_type="text/event-stream")

        try:
            events = [
                event async for event in backend.stream(payload, session_id=session_id)
            ]
            return codex_events_to_anthropic(events, model=str(body["model"]))
        except UpstreamError as exc:
            return JSONResponse(_anthropic_error(str(exc)), exc.status_code)
        except GatewayError as exc:
            return JSONResponse(_anthropic_error(str(exc)), 503)

    return app
