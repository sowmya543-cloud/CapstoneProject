import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
from typing import AsyncIterator

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("PRISM_CORS_ORIGINS", "")
    origins = [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]
    if origins:
        return origins

    return [
        "https://capstoneproject-v60y.onrender.com",
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5500",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "null",
    ]


def _resolve_index_html() -> Path | None:
    here = Path(__file__).resolve().parent
    candidates = [
        here / "index.html",
        here / "static" / "index.html",
        here.parent / "index.html",
        here.parent / "static" / "index.html",
        here.parent.parent / "index.html",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


PRISM_EXPOSED_HEADERS = [
    "x-prism-cache",
    "x-prism-difficulty",
    "x-prism-cost-usd",
    "x-prism-fallback",
    "x-prism-provider",
]

PROVIDER_HEALTH_STATE: dict[str, bool] = {
    "openai": True,
    "anthropic": True,
}

RATE_LIMIT_LOCK = asyncio.Lock()

TENANT_STATE: dict[str, dict] = {
    "sk-prism-demo-alpha": {
        "virtual_key": "sk-prism-demo-alpha",
        "team_name": "Alpha Team",
        "allowed_models": ["auto", "fast", "smart", "gpt-4o", "gpt-4o-mini", "claude-3-5-haiku", "claude-3-7-sonnet"],
        "rpm_limit": 60,
        "quota_requests": 1000,
        "used_requests": 0,
        "monthly_budget_usd": 25.0,
        "spent_usd": 0.0,
        "cache_hits": 0,
        "cache_misses": 0,
        "request_timestamps": [],
        "cache_entries": [],
    },
    "sk-prism-demo-burst": {
        "virtual_key": "sk-prism-demo-burst",
        "team_name": "Burst Team",
        "allowed_models": ["auto", "fast", "gpt-4o-mini", "claude-3-5-haiku"],
        "rpm_limit": 5,
        "quota_requests": 500,
        "used_requests": 0,
        "monthly_budget_usd": 10.0,
        "spent_usd": 0.0,
        "cache_hits": 0,
        "cache_misses": 0,
        "request_timestamps": [],
        "cache_entries": [],
    },
    "sk-prism-demo-lowbudget": {
        "virtual_key": "sk-prism-demo-lowbudget",
        "team_name": "Low Budget Team",
        "allowed_models": ["auto", "fast", "smart", "gpt-4o", "gpt-4o-mini", "claude-3-5-haiku", "claude-3-7-sonnet"],
        "rpm_limit": 60,
        "quota_requests": 100,
        "used_requests": 0,
        "monthly_budget_usd": 0.004,
        "spent_usd": 0.0,
        "cache_hits": 0,
        "cache_misses": 0,
        "request_timestamps": [],
        "cache_entries": [],
    },
}

RECENT_REQUESTS: list[dict] = []


def _extract_virtual_key(authorization: str | None) -> str:
    if authorization and authorization.startswith("Bearer "):
        return authorization.removeprefix("Bearer ").strip()
    return ""


def _ensure_tenant(virtual_key: str) -> dict:
    if virtual_key not in TENANT_STATE:
        TENANT_STATE[virtual_key] = {
            "virtual_key": virtual_key,
            "team_name": virtual_key,
            "allowed_models": ["auto", "fast", "smart", "gpt-4o-mini", "claude-3-5-haiku"],
            "rpm_limit": 60,
            "quota_requests": 1000,
            "used_requests": 0,
            "monthly_budget_usd": 25.0,
            "spent_usd": 0.0,
            "cache_hits": 0,
            "cache_misses": 0,
            "request_timestamps": [],
            "cache_entries": [],
        }
    return TENANT_STATE[virtual_key]


def _active_rpm(tenant: dict, now: float) -> int:
    recent = [ts for ts in tenant["request_timestamps"] if now - ts < 60.0]
    tenant["request_timestamps"] = recent
    return len(recent)


def _classify_difficulty(model: str, prompt: str) -> str:
    if model in {"smart", "gpt-4o", "claude-3-7-sonnet"}:
        return "smart"
    if model in {"fast", "gpt-4o-mini", "claude-3-5-haiku"}:
        return "fast"
    hard_signals = [
        "deadlock",
        "big-o",
        "complexity",
        "prove",
        "architecture",
        "distributed",
        "algorithm",
        "optimize",
        "race condition",
    ]
    lowered = prompt.lower()
    if len(prompt) > 120 or any(word in lowered for word in hard_signals):
        return "smart"
    return "fast"


def _normalize_tokens(text: str) -> set[str]:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    stop_words = {"what", "is", "the", "a", "an", "of", "city", "s", "tell", "me", "about"}
    return {tok for tok in cleaned.split() if tok and tok not in stop_words}


def _lookup_semantic_cache(tenant: dict, prompt: str) -> str | None:
    query_tokens = _normalize_tokens(prompt)
    if not query_tokens:
        return None
    for entry in reversed(tenant["cache_entries"]):
        entry_tokens = entry["tokens"]
        if not entry_tokens:
            continue
        overlap = len(query_tokens & entry_tokens) / max(len(query_tokens), len(entry_tokens))
        if overlap >= 0.5:
            return entry["response"]
    return None


def _store_semantic_cache(tenant: dict, prompt: str, response_text: str) -> None:
    tokens = _normalize_tokens(prompt)
    if tokens:
        tenant["cache_entries"].append({"tokens": tokens, "response": response_text})
        del tenant["cache_entries"][:-50]


def _record_request(
    *,
    tenant: dict,
    requested_model: str,
    resolved_model: str,
    provider: str,
    difficulty: str,
    cache_status: str,
    fallback_used: bool,
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd: float,
    latency_ms: float,
    status_code: int,
    error_type: str | None = None,
) -> None:
    if cache_status == "HIT":
        tenant["cache_hits"] += 1
    elif cache_status == "MISS":
        tenant["cache_misses"] += 1

    RECENT_REQUESTS.insert(
        0,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "team_name": tenant["team_name"],
            "requested_model": requested_model,
            "resolved_model": resolved_model,
            "provider": provider,
            "difficulty": difficulty,
            "cache_status": cache_status,
            "fallback_used": fallback_used,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_usd": cost_usd,
            "latency_ms": round(latency_ms, 1),
            "status_code": status_code,
            "error_type": error_type,
        },
    )
    del RECENT_REQUESTS[50:]


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "auto"
    messages: list[ChatMessage]
    stream: bool = False
    bypass_cache: bool = False


app = FastAPI(title="Prism LLM Gateway")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=PRISM_EXPOSED_HEADERS,
)


@app.get("/")
async def serve_home():
    index_path = _resolve_index_html()
    if index_path is not None:
        return FileResponse(index_path, media_type="text/html")
    return JSONResponse(
        status_code=404,
        content={"detail": "index.html not found"},
    )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/favicon.ico")
async def favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/usage")
async def get_usage() -> dict:
    now = time.monotonic()
    tenants_payload: list[dict] = []
    cache_map: dict[str, dict] = {}
    total_hits = 0
    total_lookups = 0

    for t in TENANT_STATE.values():
        active_rpm = _active_rpm(t, now)
        hits = t["cache_hits"]
        misses = t["cache_misses"]
        lookups = hits + misses
        hit_rate_pct = round((hits / lookups) * 100, 1) if lookups > 0 else 0.0

        total_hits += hits
        total_lookups += lookups

        cache_map[t["virtual_key"]] = {
            "hit_rate_pct": hit_rate_pct,
            "hits": hits,
            "misses": misses,
            "total_lookups": lookups,
        }
        tenants_payload.append(
            {
                "virtual_key": t["virtual_key"],
                "team_name": t["team_name"],
                "active_rpm": active_rpm,
                "rpm_limit": t["rpm_limit"],
                "quota_requests": t["quota_requests"],
                "used_requests": t["used_requests"],
                "monthly_budget_usd": t["monthly_budget_usd"],
                "spent_usd": t["spent_usd"],
            }
        )

    overall_hit_rate_pct = (
        round((total_hits / total_lookups) * 100, 1) if total_lookups > 0 else 0.0
    )
    cache_map["_overall"] = {
        "hit_rate_pct": overall_hit_rate_pct,
        "hits": total_hits,
        "total_lookups": total_lookups,
    }

    return {
        "tenants": tenants_payload,
        "cache_metrics": cache_map,
        "recent_requests": RECENT_REQUESTS,
    }


@app.post("/api/admin/provider-health")
async def provider_health(request: Request) -> dict:
    try:
        body = await request.json()
    except Exception:
        body = {}

    if isinstance(body, dict):
        provider = body.get("provider")
        if isinstance(provider, str) and provider in PROVIDER_HEALTH_STATE:
            if "healthy" in body:
                PROVIDER_HEALTH_STATE[provider] = bool(body["healthy"])
            elif "action" in body:
                PROVIDER_HEALTH_STATE[provider] = body["action"] != "fail"
        elif isinstance(body.get("providers"), dict):
            for name, state in body["providers"].items():
                if isinstance(state, dict) and "healthy" in state:
                    PROVIDER_HEALTH_STATE[name] = bool(state["healthy"])
                elif isinstance(state, bool):
                    PROVIDER_HEALTH_STATE[name] = state

    return {
        "status": "ok",
        "providers": {
            name: {"healthy": healthy} for name, healthy in PROVIDER_HEALTH_STATE.items()
        },
    }


@app.post("/v1/chat/completions")
async def chat_completions(
    payload: ChatCompletionRequest,
    request: Request,
    authorization: str | None = Header(default=None),
):
    started = time.perf_counter()
    virtual_key = _extract_virtual_key(authorization)

    if not virtual_key.startswith("sk-prism-"):
        raise HTTPException(status_code=401, detail="Invalid API key")

    tenant = _ensure_tenant(virtual_key)
    now = time.monotonic()
    prompt_text = "\n".join(m.content for m in payload.messages if m.content)
    difficulty = _classify_difficulty(payload.model, prompt_text)

    if payload.model not in tenant.get("allowed_models", []):
        _record_request(
            tenant=tenant,
            requested_model=payload.model,
            resolved_model="none",
            provider="none",
            difficulty=difficulty,
            cache_status="BYPASS",
            fallback_used=False,
            prompt_tokens=0,
            completion_tokens=0,
            cost_usd=0.0,
            latency_ms=(time.perf_counter() - started) * 1000,
            status_code=403,
            error_type="model_not_allowed",
        )
        raise HTTPException(
            status_code=403,
            detail=f"Model '{payload.model}' is not allowed for this tenant",
        )

    if tenant["spent_usd"] >= tenant["monthly_budget_usd"]:
        _record_request(
            tenant=tenant,
            requested_model=payload.model,
            resolved_model="none",
            provider="none",
            difficulty=difficulty,
            cache_status="BYPASS",
            fallback_used=False,
            prompt_tokens=0,
            completion_tokens=0,
            cost_usd=0.0,
            latency_ms=(time.perf_counter() - started) * 1000,
            status_code=402,
            error_type="budget_exceeded",
        )
        raise HTTPException(status_code=402, detail="Tenant budget exceeded")

    if tenant["used_requests"] >= tenant["quota_requests"]:
        _record_request(
            tenant=tenant,
            requested_model=payload.model,
            resolved_model="none",
            provider="none",
            difficulty=difficulty,
            cache_status="BYPASS",
            fallback_used=False,
            prompt_tokens=0,
            completion_tokens=0,
            cost_usd=0.0,
            latency_ms=(time.perf_counter() - started) * 1000,
            status_code=429,
            error_type="quota_exceeded",
        )
        raise HTTPException(status_code=429, detail="Tenant quota exceeded")

    async with RATE_LIMIT_LOCK:
        current_rpm = _active_rpm(tenant, now)
        if current_rpm >= tenant["rpm_limit"]:
            _record_request(
                tenant=tenant,
                requested_model=payload.model,
                resolved_model="none",
                provider="none",
                difficulty=difficulty,
                cache_status="BYPASS",
                fallback_used=False,
                prompt_tokens=0,
                completion_tokens=0,
                cost_usd=0.0,
                latency_ms=(time.perf_counter() - started) * 1000,
                status_code=429,
                error_type="rate_limit_exceeded",
            )
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({tenant['rpm_limit']} RPM)",
            )
        tenant["request_timestamps"].append(now)

    simulate_failover = "SIMULATE_FAILOVER" in prompt_text
    if simulate_failover or not PROVIDER_HEALTH_STATE.get("openai", True):
        provider = "anthropic"
        fallback_used = True
        resolved_model = "claude-3-7-sonnet" if difficulty == "smart" else "claude-3-5-haiku"
    else:
        provider = "openai"
        fallback_used = False
        resolved_model = "gpt-4o" if difficulty == "smart" else "gpt-4o-mini"

    cached_reply = None if payload.bypass_cache else _lookup_semantic_cache(tenant, prompt_text)
    if cached_reply is not None:
        cache_status = "HIT"
        request_cost = 0.0
        response_text = cached_reply
    else:
        cache_status = "BYPASS" if payload.bypass_cache else "MISS"
        request_cost = 0.0025 if difficulty == "smart" else 0.0015
        response_text = (
            f"[{resolved_model} via {provider}] Processed ({difficulty}): {prompt_text[:120]}"
        )
        if not payload.bypass_cache:
            _store_semantic_cache(tenant, prompt_text, response_text)

    tenant["request_timestamps"].append(now)
    tenant["used_requests"] += 1
    tenant["spent_usd"] = round(tenant["spent_usd"] + request_cost, 6)

    prompt_tokens = sum(len(m.content.split()) for m in payload.messages)
    completion_tokens = max(1, len(response_text.split()))
    latency_ms = (time.perf_counter() - started) * 1000

    _record_request(
        tenant=tenant,
        requested_model=payload.model,
        resolved_model=resolved_model,
        provider=provider,
        difficulty=difficulty,
        cache_status=cache_status,
        fallback_used=fallback_used,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=request_cost,
        latency_ms=latency_ms,
        status_code=200,
    )

    headers = {
        "x-prism-cache": cache_status,
        "x-prism-difficulty": difficulty,
        "x-prism-cost-usd": f"{request_cost:g}",
        "x-prism-provider": provider,
        "x-prism-fallback": "true" if fallback_used else "false",
    }

    if payload.stream:
        async def event_stream() -> AsyncIterator[str]:
            sample_chunks = [
                {"id": "chatcmpl-prism", "object": "chat.completion.chunk", "choices": [{"delta": {"content": "Streaming "}}]},
                {"id": "chatcmpl-prism", "object": "chat.completion.chunk", "choices": [{"delta": {"content": "response."}}]},
            ]
            for chunk in sample_chunks:
                yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                **headers,
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return JSONResponse(
        status_code=200,
        headers=headers,
        content={
            "id": "chatcmpl-prism",
            "object": "chat.completion",
            "model": resolved_model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": response_text,
                    },
                    "finish_reason": "stop",
                }
            ],
        },
    )