"""Gateway health reporting."""

from typing import Any

from .._health import public_upstream_url
from .._opencode import OpenCodeBackend


def register_health(app, backend, process_identity, *, opencode, relaying):
    try:
        from fastapi.responses import JSONResponse
    except ImportError as exc:
        raise RuntimeError("Gateway server requires scitex-genai[gateway]") from exc

    @app.get("/health")
    async def health() -> Any:
        if opencode:
            assert isinstance(backend, OpenCodeBackend)
            return {
                "status": "ok",
                "provider": "opencode-serve",
                "serve_url": backend.serve_url,
            }
        if relaying:
            members = backend.pool.status()
            if not backend.active_health_probe:
                drain = await backend.pool.drain_state()
                for member in members:
                    member["url"] = public_upstream_url(member["url"])
                status = {
                    "status": "draining" if drain.draining else "ok",
                    "ready": drain.ready,
                    "provider": backend.provider,
                    "health_strategy": backend.health_strategy,
                    "upstreams": [
                        public_upstream_url(upstream.base_url)
                        for upstream in backend.pool.upstreams
                    ],
                    "members": members,
                    "active_members": sum(member["active"] for member in members),
                    "in_flight": drain.in_flight,
                    "queued": drain.queued,
                    "held": sum(member.get("held", 0) for member in members),
                    "draining": drain.draining,
                    "cache_admission": backend.cache_admission.snapshot(),
                    "continuation_qos": backend.continuation_qos.snapshot(),
                    "request_lifecycle": backend.request_health_snapshot(),
                    "cache_report": {
                        "mode": (
                            "sglang-openai-enabled"
                            if backend.cache_report_enabled
                            else "disabled"
                        )
                    },
                    "external": backend.health_status(),
                    "gateway": process_identity.as_dict(),
                }
                if any("token_capacity" in member for member in members):
                    status["input_tokens_in_flight"] = sum(
                        member["input_tokens_in_flight"] for member in members
                    )
                    status["input_tokens_queued"] = sum(
                        member["input_tokens_queued"] for member in members
                    )
                return status if drain.ready else JSONResponse(status, status_code=503)
            reachability = await backend.probe_upstreams()
            members = backend.pool.status()
            for member, observed in zip(members, reachability, strict=True):
                admission_eligible = member["active"]
                member["url"] = public_upstream_url(member["url"])
                member["configured"] = True
                member["admission_eligible"] = admission_eligible
                member["reachable"] = observed.reachable
                member["ready"] = observed.readiness
                member["active"] = admission_eligible and observed.readiness
                member["reachability"] = observed.as_dict()
            active_members = sum(member["active"] for member in members)
            reachable_members = sum(member["reachable"] for member in members)
            ready_members = sum(member["ready"] for member in members)
            admission_eligible_members = sum(
                member["admission_eligible"] for member in members
            )
            drain = await backend.pool.drain_state()
            status = {
                "status": (
                    "draining"
                    if drain.draining
                    else ("ok" if active_members else "degraded")
                ),
                "ready": drain.ready and bool(active_members),
                "provider": backend.provider,
                "health_strategy": backend.health_strategy,
                "upstreams": [
                    public_upstream_url(upstream.base_url)
                    for upstream in backend.pool.upstreams
                ],
                "members": members,
                "configured_members": len(members),
                "admission_eligible_members": admission_eligible_members,
                "reachable_members": reachable_members,
                "ready_members": ready_members,
                "active_members": active_members,
                "in_flight": drain.in_flight,
                "queued": drain.queued,
                "held": sum(member.get("held", 0) for member in members),
                "draining": drain.draining,
                "cache_admission": backend.cache_admission.snapshot(),
                "continuation_qos": backend.continuation_qos.snapshot(),
                "request_lifecycle": backend.request_health_snapshot(),
                "cache_report": {
                    "mode": (
                        "sglang-openai-enabled"
                        if backend.cache_report_enabled
                        else "disabled"
                    )
                },
                "gateway": process_identity.as_dict(),
            }
            if not active_members and not drain.draining:
                status["reason"] = (
                    "no_inference_upstream_reachable"
                    if not reachable_members
                    else "reachable_upstreams_not_admission_eligible"
                )
            if any("token_capacity" in member for member in members):
                status["input_tokens_in_flight"] = sum(
                    member["input_tokens_in_flight"] for member in members
                )
                status["input_tokens_queued"] = sum(
                    member["input_tokens_queued"] for member in members
                )
            return status if status["ready"] else JSONResponse(status, status_code=503)
        return {
            "status": "ok",
            "provider": "openai-codex",
            "accounts": len(backend.pool.accounts),
            "gateway": process_identity.as_dict(),
        }
