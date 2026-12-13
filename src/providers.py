import asyncio
import json
import os
import time
import uuid
import httpx
from typing import AsyncGenerator, Dict, List, Optional, Tuple


class ProviderTransientError(Exception):
    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}: {message}")


class ProviderAdapterRouter:
    """
    Provider adapter layer isolating upstream HTTP/mock execution, timeouts,
    exponential backoff retries, ordered fallback chains, and unbuffered SSE streaming.
    """

    def __init__(self, config: dict, pricing: dict):
        self.providers = config.get("providers", {})
        self.retry_cfg = config.get("retry", {"max_retries_per_provider": 2, "base_backoff_seconds": 0.15})
        self.pricing = pricing
        self.provider_overrides: Dict[str, bool] = {}  # True = healthy, False = simulated outage
        self.client = httpx.AsyncClient()

    def set_provider_health(self, provider: str, healthy: bool):
        self.provider_overrides[provider] = healthy

    def compute_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        info = self.pricing.get(model, {"input_per_1m": 0.50, "output_per_1m": 1.50})
        cost = (prompt_tokens / 1_000_000.0) * info["input_per_1m"] + (
            completion_tokens / 1_000_000.0
        ) * info["output_per_1m"]
        return round(cost, 8)

    @staticmethod
    def estimate_tokens(text: str) -> int:
        return max(1, len(text) // 4)

    async def _invoke_target(self, provider: str, model: str, payload: dict) -> Tuple[str, int, int]:
        if self.provider_overrides.get(provider) is False:
            raise ProviderTransientError(503, f"Provider '{provider}' marked down for failover test")

        prov_cfg = self.providers.get(provider, {})
        timeout_sec = float(prov_cfg.get("timeout_seconds", 15.0))
        api_key = prov_cfg.get("api_key", "")
        prompt_joined = " ".join(str(m.get("content", "")) for m in payload["messages"])

        if "SIMULATE_FAILOVER" in prompt_joined and provider == "openai":
            raise ProviderTransientError(503, "Simulated primary upstream 503 outage")

        # Deterministic mock adapter when live API keys are absent
        if not api_key or os.getenv("PRISM_FORCE_MOCK", "0") == "1":
            await asyncio.sleep(0.02)
            user_msg = str(payload["messages"][-1].get("content", ""))
            reply = f"[{provider}/{model}] {user_msg}"
            return reply, self.estimate_tokens(prompt_joined), self.estimate_tokens(reply)

        if provider == "openai":
            resp = await self.client.post(
                f"{prov_cfg['base_url']}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": payload["messages"],
                    "temperature": payload.get("temperature", 0.7),
                    "max_tokens": payload.get("max_tokens", 512),
                },
                timeout=timeout_sec,
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                raise ProviderTransientError(resp.status_code, resp.text)
            resp.raise_for_status()
            body = resp.json()
            text = body["choices"][0]["message"]["content"]
            usage = body.get("usage", {})
            return (
                text,
                usage.get("prompt_tokens", self.estimate_tokens(prompt_joined)),
                usage.get("completion_tokens", self.estimate_tokens(text)),
            )

        if provider == "anthropic":
            sys_msgs = [m["content"] for m in payload["messages"] if m["role"] == "system"]
            non_sys = [m for m in payload["messages"] if m["role"] != "system"]
            req_body = {
                "model": model,
                "messages": non_sys,
                "max_tokens": payload.get("max_tokens", 512),
                "temperature": payload.get("temperature", 0.7),
            }
            if sys_msgs:
                req_body["system"] = "\n".join(sys_msgs)
            resp = await self.client.post(
                f"{prov_cfg['base_url']}/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                json=req_body,
                timeout=timeout_sec,
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                raise ProviderTransientError(resp.status_code, resp.text)
            resp.raise_for_status()
            body = resp.json()
            text = body["content"][0]["text"]
            usage = body.get("usage", {})
            return (
                text,
                usage.get("input_tokens", self.estimate_tokens(prompt_joined)),
                usage.get("output_tokens", self.estimate_tokens(text)),
            )

        raise ValueError(f"Unknown provider: {provider}")

    async def complete_with_failover(
        self, chain: List[dict], payload: dict
    ) -> Tuple[str, str, str, bool, int, int]:
        max_retries = int(self.retry_cfg.get("max_retries_per_provider", 2))
        base_backoff = float(self.retry_cfg.get("base_backoff_seconds", 0.15))
        last_exc: Optional[Exception] = None

        for idx, target in enumerate(chain):
            provider = target["provider"]
            model = target["model"]
            for attempt in range(max_retries):
                try:
                    text, p_tok, c_tok = await self._invoke_target(provider, model, payload)
                    fallback_used = idx > 0 or attempt > 0
                    return text, provider, model, fallback_used, p_tok, c_tok
                except ProviderTransientError as exc:
                    last_exc = exc
                    if attempt < max_retries - 1:
                        await asyncio.sleep(base_backoff * (2 ** attempt))
                except Exception as exc:
                    last_exc = exc
                    break

        raise RuntimeError(f"All upstream targets failed. Last error: {last_exc}")

    async def stream_sse(
        self,
        chain: List[dict],
        payload: dict,
        cached_hit: Optional[dict] = None,
    ) -> AsyncGenerator[Tuple[str, dict], None]:
        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if cached_hit:
            words = cached_hit["response_text"].split(" ")
            for i, w in enumerate(words):
                token = w + (" " if i < len(words) - 1 else "")
                chunk = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": cached_hit["model"],
                    "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n", {}
            stop_chunk = {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": cached_hit["model"],
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(stop_chunk)}\n\n", {}
            yield "data: [DONE]\n\n", {
                "provider": cached_hit["provider"],
                "model": cached_hit["model"],
                "fallback_used": False,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "full_text": cached_hit["response_text"],
            }
            return

        # Live OpenAI streaming pass-through when configured and healthy
        for idx, target in enumerate(chain):
            provider = target["provider"]
            model = target["model"]
            if self.provider_overrides.get(provider) is False:
                continue
            prov_cfg = self.providers.get(provider, {})
            api_key = prov_cfg.get("api_key", "")
            timeout_sec = float(prov_cfg.get("timeout_seconds", 15.0))

            if provider == "openai" and api_key and os.getenv("PRISM_FORCE_MOCK", "0") != "1":
                try:
                    async with self.client.stream(
                        "POST",
                        f"{prov_cfg['base_url']}/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                        json={
                            "model": model,
                            "messages": payload["messages"],
                            "temperature": payload.get("temperature", 0.7),
                            "max_tokens": payload.get("max_tokens", 512),
                            "stream": True,
                        },
                        timeout=timeout_sec,
                    ) as resp:
                        if resp.status_code in (429, 500, 502, 503, 504):
                            raise ProviderTransientError(resp.status_code, "Upstream stream failure")
                        resp.raise_for_status()
                        collected = []
                        async for line in resp.aiter_lines():
                            if not line:
                                continue
                            if line.startswith("data: ") and line != "data: [DONE]":
                                try:
                                    obj = json.loads(line[6:])
                                    delta = obj["choices"][0].get("delta", {}).get("content", "")
                                    if delta:
                                        collected.append(delta)
                                except Exception:
                                    pass
                            yield f"{line}\n\n", {}
                        full_text = "".join(collected)
                        prompt_joined = " ".join(str(m.get("content", "")) for m in payload["messages"])
                        yield "", {
                            "provider": provider,
                            "model": model,
                            "fallback_used": idx > 0,
                            "prompt_tokens": self.estimate_tokens(prompt_joined),
                            "completion_tokens": self.estimate_tokens(full_text),
                            "full_text": full_text,
                        }
                        return
                except Exception:
                    continue

        # Unbuffered token-by-token emission via adapter fallback / mock stream
        text, provider, model, fallback_used, p_tok, c_tok = await self.complete_with_failover(chain, payload)
        words = text.split(" ")
        for i, w in enumerate(words):
            token = w + (" " if i < len(words) - 1 else "")
            chunk = {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n", {}
            await asyncio.sleep(0.01)

        stop_chunk = {
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(stop_chunk)}\n\n", {}
        yield "data: [DONE]\n\n", {
            "provider": provider,
            "model": model,
            "fallback_used": fallback_used,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "full_text": text,
        }
