"""Authenticated token counting and context check routes."""

import asyncio
import json
from dataclasses import asdict
from typing import Any

from ...context import ContextOverflowError, check_context
from .._errors import openai_error
from .._inference import estimate_input_tokens


def _estimate_tokens(body: dict[str, Any]) -> int:
    """Conservative fallback until a Codex tokenizer is exposed."""
    serialized = json.dumps(
        {"system": body.get("system"), "messages": body.get("messages")},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return estimate_input_tokens(serialized.encode("utf-8"))


def register_context_check(app, authorized):
    try:
        from fastapi import Request
        from fastapi.responses import JSONResponse
    except ImportError as exc:
        raise RuntimeError("Gateway server requires scitex-genai[gateway]") from exc

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request) -> Any:
        if not authorized(request):
            return JSONResponse(
                {
                    "type": "error",
                    "error": {
                        "type": "authentication_error",
                        "message": "Invalid API key",
                    },
                },
                401,
            )
        body = await request.json()
        return {"input_tokens": _estimate_tokens(body)}

    @app.post("/v1/context/check")
    async def context_check(request: Request) -> Any:
        if not authorized(request):
            return JSONResponse(
                openai_error("Invalid API key", "authentication_error", 401), 401
            )
        try:
            body = await request.json()
            if not isinstance(body, dict) or ("text" in body) == ("messages" in body):
                raise ValueError("Send exactly one of text or messages")
            if "text" in body and not isinstance(body["text"], str):
                raise ValueError("text must be a string")
            if "messages" in body and not isinstance(body["messages"], list):
                raise ValueError("messages must be an array")
            result = await asyncio.to_thread(
                check_context,
                body["text"] if "text" in body else body["messages"],
                model=body.get("model"),
                context_size=body.get("context_size"),
                answer_tokens=body.get("answer_tokens", 1024),
                input_tokens=body.get("input_tokens"),
            )
        except ContextOverflowError as exc:
            error = openai_error(str(exc), "context_length_exceeded", 400)
            error["error"].update(asdict(exc.check), input_limit=exc.check.input_limit)
            return JSONResponse(error, 400)
        except ValueError as exc:
            return JSONResponse(
                openai_error(str(exc), "invalid_request_error", 400), 400
            )
        return {**asdict(result), "input_limit": result.input_limit}
