import json
import os
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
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


@app.post("/v1/chat/completions")
async def chat_completions(
    payload: ChatCompletionRequest,
    request: Request,
    authorization: str | None = Header(default=None),
):
    if not authorization or not authorization.startswith("Bearer sk-prism-"):
        raise HTTPException(status_code=401, detail="Invalid API key")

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