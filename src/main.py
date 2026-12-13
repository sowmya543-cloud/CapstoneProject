import json
import os
from typing import Any, AsyncIterator

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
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
        "null",  # Allows opening a local HTML file directly in a browser
    ]


PRISM_EXPOSED_HEADERS = [
    "x-prism-cache",
    "x-prism-difficulty",
    "x-prism-cost-usd",
    "x-prism-fallback",
    "x-prism-provider",
]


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


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat_completions(
    payload: ChatCompletionRequest,
    request: Request,
    authorization: str | None = Header(default=None),
):
    # 1. Authenticate virtual key -> 401 if invalid/missing
    # tenant = await auth_service.validate_bearer(authorization)
    if not authorization or not authorization.startswith("Bearer sk-prism-"):
        raise HTTPException(status_code=401, detail="Invalid API key")

    # 2. Enforce tenant model allowlist -> 403 if disallowed
    # if not tenant.allows_model(payload.model):
    #     raise HTTPException(status_code=403, detail="Model not allowed for tenant")

    # 3. Enforce sliding-window RPM & monthly USD budget -> 429 / 402
    # await rate_limiter.check_and_consume(tenant, request)
    # await budget_guard.check_budget(tenant, payload)

    # 4. Route ('fast' vs 'smart'), check tenant-scoped semantic cache, and call provider/failover
    # result = await gateway_engine.execute(tenant=tenant, payload=payload)
    headers = {
        "x-prism-cache": "MISS",
        "x-prism-difficulty": "fast",
        "x-prism-cost-usd": "0.0",
        "x-prism-provider": "openai",
        "x-prism-fallback": "false",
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
            "model": payload.model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Wire your router, cache, rate limiter, and provider client into this handler.",
                    },
                    "finish_reason": "stop",
                }
            ],
        },
    )