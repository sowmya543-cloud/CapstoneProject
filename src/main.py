import json
import os
from pathlib import Path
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