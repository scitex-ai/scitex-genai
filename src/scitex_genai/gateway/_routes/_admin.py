"""Authenticated gateway administration routes."""

import math
from typing import Any

from .._drain import DEFAULT_DRAIN_TIMEOUT_S
from .._errors import openai_error as _openai_error
from .._inference import (
    InferenceDrainTimeout,
    InferenceMemberQuiesceTimeout,
    InferenceMemberResumeError,
)


def register_admin(app, backend, authorized, process_identity):
    try:
        from fastapi import APIRouter, Request
        from fastapi.responses import JSONResponse
    except ImportError as exc:
        raise RuntimeError("Gateway server requires scitex-genai[gateway]") from exc

    admin = APIRouter()

    @admin.get("/admin/status")
    async def operator_status(request: Request) -> Any:
        """Authenticated, payload-free gateway admission/relay metrics."""
        if not authorized(request):
            return JSONResponse(
                _openai_error("Invalid API key", "authentication_error", 401),
                401,
            )
        status = await backend.observability_snapshot()
        status["gateway"] = process_identity.as_dict()
        return status

    @admin.post("/admin/drain")
    async def begin_drain(
        request: Request, timeout_s: float = DEFAULT_DRAIN_TIMEOUT_S
    ) -> Any:
        if not authorized(request):
            return JSONResponse(
                _openai_error("Invalid API key", "authentication_error", 401),
                401,
            )
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            return JSONResponse(
                _openai_error(
                    "drain timeout_s must be finite and > 0",
                    "invalid_request_error",
                    400,
                ),
                400,
            )
        try:
            state = await backend.pool.begin_drain(timeout_s)
        except InferenceDrainTimeout as exc:
            return JSONResponse(
                {
                    **_openai_error(str(exc), "drain_timeout", 409),
                    **exc.state.as_dict(),
                },
                409,
            )
        return state.as_dict()

    @admin.post("/admin/resume")
    async def cancel_drain(request: Request) -> Any:
        if not authorized(request):
            return JSONResponse(
                _openai_error("Invalid API key", "authentication_error", 401),
                401,
            )
        await backend.pool.resume()
        return (await backend.pool.drain_state()).as_dict()

    @admin.post("/admin/members/{alias}/quiesce")
    async def quiesce_member(
        alias: str, request: Request, timeout_s: float = DEFAULT_DRAIN_TIMEOUT_S
    ) -> Any:
        if not authorized(request):
            return JSONResponse(
                _openai_error("Invalid API key", "authentication_error", 401),
                401,
            )
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            return JSONResponse(
                _openai_error(
                    "quiesce timeout_s must be finite and > 0",
                    "invalid_request_error",
                    400,
                ),
                400,
            )
        try:
            state = await backend.quiesce_member(alias, timeout_s)
        except KeyError:
            return JSONResponse(
                _openai_error(
                    f"Unknown inference member: {alias}",
                    "member_not_found",
                    404,
                ),
                404,
            )
        except InferenceMemberQuiesceTimeout as exc:
            return JSONResponse(
                {
                    **_openai_error(str(exc), "member_quiesce_timeout", 409),
                    **exc.state.as_dict(),
                },
                409,
            )
        return state.as_dict()

    @admin.post("/admin/members/{alias}/resume")
    async def resume_member(alias: str, request: Request) -> Any:
        if not authorized(request):
            return JSONResponse(
                _openai_error("Invalid API key", "authentication_error", 401),
                401,
            )
        try:
            state = await backend.resume_member(alias)
        except KeyError:
            return JSONResponse(
                _openai_error(
                    f"Unknown inference member: {alias}",
                    "member_not_found",
                    404,
                ),
                404,
            )
        except InferenceMemberResumeError as exc:
            return JSONResponse(
                _openai_error(str(exc), "member_resume_validation_failed", 409),
                409,
            )
        return state.as_dict()

    app.include_router(admin)
