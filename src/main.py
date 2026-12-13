import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from src.config import load_gateway_bundle
from src.models import ChatCompletionRequest
from src.providers import ProviderAdapterRouter
from src.router import DifficultyRouter
from src.semantic_cache import TenantSemanticCache
from src.store import GatewayStore

bundle = load_gateway_bundle()
cfg = bundle["config"]
db_path = cfg["server"]["db_path"]

store = GatewayStore(db_path=db_path, seed_tenants=bundle["tenants"])
cache = TenantSemanticCache(
    db_path=db_path,
    enabled=cfg["cache"]["enabled"],
    similarity_threshold=cfg["cache"]["similarity_threshold"],
    ttl_seconds=cfg["cache"]["ttl_seconds"],
    max_entries_per_key=cfg["cache"]["max_entries_per_key"],
)
adapter = ProviderAdapterRouter(config=cfg, pricing=bundle["pricing"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    await store.initialize()
    yield
    await adapter.client.aclose()


app = FastAPI(title="Prism: LLM Gateway & Semantic Cache", version="1.0.0", lifespan=lifespan)


def extract_virtual_key(authorization: Optional[str]) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        return ""
    return authorization.removeprefix("Bearer ").strip()


def resolve_routing_chain(requested_model: str, messages: list) -> tuple[str, list]:
    aliases = cfg["aliases"]
    if requested_model == "auto":
        tier, _, _ = DifficultyRouter.classify(messages)
        return tier, aliases[tier]
    if requested_model in aliases:
        return requested_model, aliases[requested_model]

    all_targets = aliases["fast"] + aliases["smart"]
    primary = [t for t in all_targets if t["model"] == requested_model]
    fallbacks = [t for t in all_targets if t["model"] != requested_model]
    return "explicit", (primary + fallbacks) if primary else all_targets


@app.post("/v1/chat/completions")
async def chat_completions(
    req: ChatCompletionRequest,
    authorization: Optional[str] = Header(default=None),
):
    t0 = time.perf_counter()
    virtual_key = extract_virtual_key(authorization)
    messages_dicts = [m.model_dump() for m in req.messages]
    reserve_usd = 0.0002

    admitted, status_code, err_code, detail, tenant = await store.admit(
        virtual_key=virtual_key,
        requested_model=req.model,
        reserve_usd=reserve_usd,
    )
    if not admitted or tenant is None:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        await store.record_completion(
            virtual_key=virtual_key or "anonymous",
            team_name=tenant.team_name if tenant else "Unknown",
            requested_model=req.model,
            resolved_model="none",
            provider="none",
            difficulty="none",
            status_code=status_code,
            prompt_tokens=0,
            completion_tokens=0,
            cost_usd=0.0,
            cache_status="BYPASS",
            fallback_used=False,
            latency_ms=latency_ms,
            reserved_usd=0.0,
            error_type=err_code,
        )
        raise HTTPException(
            status_code=status_code,
            detail={"error": {"code": err_code, "message": detail}},
        )

    difficulty, chain = resolve_routing_chain(req.model, messages_dicts)

    cached = None
    if not req.bypass_cache:
        cached = await cache.lookup(virtual_key, messages_dicts, temperature=req.temperature or 0.7)

    if req.stream:
        cached_dict = (
            {
                "response_text": cached.response_text,
                "provider": cached.provider,
                "model": cached.model,
            }
            if cached
            else None
        )
        init_provider = cached.provider if cached else chain[0]["provider"]
        cache_flag = "HIT" if cached else "MISS"

        async def event_generator():
            meta = {}
            async for line, telemetry in adapter.stream_sse(chain, req.model_dump(), cached_hit=cached_dict):
                if telemetry:
                    meta.update(telemetry)
                if line:
                    yield line

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            chosen_model = meta.get("model", chain[0]["model"])
            chosen_provider = meta.get("provider", init_provider)
            p_tok = meta.get("prompt_tokens", 0)
            c_tok = meta.get("completion_tokens", 0)
            cost_usd = 0.0 if cached else adapter.compute_cost(chosen_model, p_tok, c_tok)

            if not cached and meta.get("full_text"):
                await cache.store(virtual_key, messages_dicts, meta["full_text"], chosen_model, chosen_provider)

            await store.record_completion(
                virtual_key=virtual_key,
                team_name=tenant.team_name,
                requested_model=req.model,
                resolved_model=chosen_model,
                provider=chosen_provider,
                difficulty=difficulty,
                status_code=200,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                cost_usd=cost_usd,
                cache_status=cache_flag,
                fallback_used=meta.get("fallback_used", False),
                latency_ms=latency_ms,
                reserved_usd=reserve_usd,
            )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "x-prism-provider": init_provider,
                "x-prism-cache": cache_flag,
                "x-prism-fallback": "false",
                "x-prism-cost-usd": "0.000000" if cached else "streaming",
                "x-prism-difficulty": difficulty,
            },
        )

    if cached:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        await store.record_completion(
            virtual_key=virtual_key,
            team_name=tenant.team_name,
            requested_model=req.model,
            resolved_model=cached.model,
            provider=cached.provider,
            difficulty=difficulty,
            status_code=200,
            prompt_tokens=0,
            completion_tokens=0,
            cost_usd=0.0,
            cache_status="HIT",
            fallback_used=False,
            latency_ms=latency_ms,
            reserved_usd=reserve_usd,
        )
        return JSONResponse(
            content={
                "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": cached.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": cached.response_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            },
            headers={
                "x-prism-provider": cached.provider,
                "x-prism-cache": "HIT",
                "x-prism-fallback": "false",
                "x-prism-cost-usd": "0.000000",
                "x-prism-difficulty": difficulty,
            },
        )

    try:
        text, provider, chosen_model, fallback_used, p_tok, c_tok = await adapter.complete_with_failover(
            chain, req.model_dump()
        )
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        await store.record_completion(
            virtual_key=virtual_key,
            team_name=tenant.team_name,
            requested_model=req.model,
            resolved_model="none",
            provider="none",
            difficulty=difficulty,
            status_code=502,
            prompt_tokens=0,
            completion_tokens=0,
            cost_usd=0.0,
            cache_status="MISS",
            fallback_used=True,
            latency_ms=latency_ms,
            reserved_usd=reserve_usd,
            error_type="upstream_unavailable",
        )
        raise HTTPException(
            status_code=502,
            detail={"error": {"code": "upstream_unavailable", "message": str(exc)}},
        )

    cost_usd = adapter.compute_cost(chosen_model, p_tok, c_tok)
    await cache.store(virtual_key, messages_dicts, text, chosen_model, provider)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    await store.record_completion(
        virtual_key=virtual_key,
        team_name=tenant.team_name,
        requested_model=req.model,
        resolved_model=chosen_model,
        provider=provider,
        difficulty=difficulty,
        status_code=200,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        cost_usd=cost_usd,
        cache_status="MISS",
        fallback_used=fallback_used,
        latency_ms=latency_ms,
        reserved_usd=reserve_usd,
    )

    return JSONResponse(
        content={
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": chosen_model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
            },
        },
        headers={
            "x-prism-provider": provider,
            "x-prism-cache": "MISS",
            "x-prism-fallback": str(fallback_used).lower(),
            "x-prism-cost-usd": f"{cost_usd:.6f}",
            "x-prism-difficulty": difficulty,
        },
    )


class ProviderToggle(BaseModel):
    provider: str
    healthy: bool


@app.post("/api/admin/provider-health")
async def toggle_provider_health(body: ProviderToggle):
    adapter.set_provider_health(body.provider, body.healthy)
    return {"provider": body.provider, "healthy": body.healthy}


@app.get("/api/usage")
async def usage_summary():
    summary = await store.get_usage_summary()
    summary["cache_metrics"] = cache.get_metrics()
    return summary


@app.get("/")
async def ops_console():
    return FileResponse(Path("static/index.html"))
