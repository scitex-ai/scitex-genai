"""OpenAI-compatible routes backed by OpenCode."""

import json
from collections.abc import AsyncIterator
from typing import Any

from .._errors import GatewayError, UpstreamError
from .._errors import openai_error as _openai_error


def register_opencode(app, backend, authorized):
    try:
        from fastapi import Request
        from fastapi.responses import JSONResponse, StreamingResponse
    except ImportError as exc:
        raise RuntimeError("Gateway server requires scitex-genai[gateway]") from exc

    @app.post("/v1/chat/completions")
    async def opencode_chat_completions(request: Request) -> Any:
        """OpenAI chat completions through the local opencode harness."""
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
                raise GatewayError("Chat completions request requires a model")
        except (ValueError, GatewayError) as exc:
            return JSONResponse(
                _openai_error(str(exc), "invalid_request_error", 400), 400
            )
        try:
            result = await backend.complete(body)
        except UpstreamError as exc:
            return JSONResponse(
                _openai_error(str(exc), exc.error_type, exc.status_code),
                exc.status_code,
            )
        except GatewayError as exc:
            return JSONResponse(_openai_error(str(exc), "api_error", 503), 503)
        import time as _time
        import uuid as _uuid

        completion_id = _uuid.uuid4().hex[:12]
        completion = {
            "id": f"chatcmpl-{completion_id}",
            "object": "chat.completion",
            "created": int(_time.time()),
            "model": result["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result["text"]},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
        }
        if body.get("stream") is True:
            chunk_id = completion["id"]
            created = completion["created"]
            model = completion["model"]
            text = result["text"]

            def _chunk(payload: dict[str, Any]) -> str:
                return "data: " + json.dumps(payload, separators=(",", ":")) + "\n\n"

            async def stream_opencode() -> AsyncIterator[str]:
                yield _chunk(
                    {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant"},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
                yield _chunk(
                    {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": text},
                                "finish_reason": None,
                            }
                        ],
                    }
                )
                yield _chunk(
                    {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                )
                yield "data: [DONE]\n\n"

            return StreamingResponse(stream_opencode(), media_type="text/event-stream")
        return completion

    @app.get("/v1/models")
    async def opencode_models(request: Request) -> Any:
        if not authorized(request):
            return JSONResponse(
                _openai_error("Invalid API key", "authentication_error", 401),
                401,
            )
        return {
            "object": "list",
            "data": [
                {
                    "id": "muse-spark-1.3-contributor-free",
                    "object": "model",
                    "owned_by": "opencode",
                }
            ],
        }
