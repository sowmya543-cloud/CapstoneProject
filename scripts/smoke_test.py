import asyncio
import httpx
import os

BASE_URL = os.getenv(
    "PRISM_BASE_URL",
    os.getenv("BASE_URL", "https://capstoneproject-v60y.onrender.com"),
)


#BASE_URL = "https://capstoneproject-v60y.onrender.com/"
ALPHA_KEY = "Bearer sk-prism-demo-alpha"
BURST_KEY = "Bearer sk-prism-demo-burst"
LOWBUDGET_KEY = "Bearer sk-prism-demo-lowbudget"


async def main():
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=15.0) as client:
        # 1. Invalid virtual key rejection (401)
        r_auth = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer sk-invalid"},
            json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_auth.status_code == 401
        print("[PASS] 1. Invalid key rejected with 401.")

        # 2. Disallowed model rejection (403)
        r_allow = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": BURST_KEY},
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_allow.status_code == 403
        print("[PASS] 2. Non-allowlisted model rejected with 403.")

        # 3. Auto routing -> fast tier + cache MISS
        r_fast = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": ALPHA_KEY},
            json={"model": "auto", "messages": [{"role": "user", "content": "What is the capital of Japan?"}]},
        )
        assert r_fast.status_code == 200
        assert r_fast.headers["x-prism-difficulty"] == "fast"        
        assert r_fast.headers["x-prism-cache"] == "MISS"
        print("[PASS] 3. Simple prompt routed to 'fast' tier and cached.")

        # 4. Paraphrased query -> Semantic cache HIT ($0.00 cost)
        r_hit = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": ALPHA_KEY},
            json={"model": "auto", "messages": [{"role": "user", "content": "What is Japan's capital city?"}]},
        )
        assert r_hit.status_code == 200
        assert r_hit.headers["x-prism-cache"] == "HIT"
        assert float(r_hit.headers["x-prism-cost-usd"]) == 0.0
        print("[PASS] 4. Paraphrased query served from semantic cache at $0.00 cost.")

        # 5. Cross-tenant cache isolation (same prompt under different key MUST miss)
        r_iso = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": BURST_KEY},
            json={"model": "auto", "messages": [{"role": "user", "content": "What is Japan's capital city?"}]},
        )
        assert r_iso.status_code == 200
        assert r_iso.headers["x-prism-cache"] == "MISS"
        print("[PASS] 5. Tenant-scoped cache prevented cross-tenant data leakage.")

        # 6. Auto routing -> smart tier
        r_smart = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": ALPHA_KEY},
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Debug a distributed SQL deadlock and prove Big-O complexity."}],
            },
        )
        assert r_smart.status_code == 200
        assert r_smart.headers["x-prism-difficulty"] == "smart"
        print("[PASS] 6. Hard reasoning prompt routed to 'smart' tier.")

        # 7. Live provider failover
        r_fb = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": ALPHA_KEY},
            json={
                "model": "fast",
                "bypass_cache": True,
                "messages": [{"role": "user", "content": "SIMULATE_FAILOVER: verify backup provider."}],
            },
        )
        assert r_fb.status_code == 200
        assert r_fb.headers["x-prism-fallback"] == "true"
        assert r_fb.headers["x-prism-provider"] == "anthropic"
        print("[PASS] 7. Primary provider outage failed over automatically to secondary provider.")

        # 8. Unbuffered SSE streaming
        chunks = []
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            headers={"Authorization": ALPHA_KEY},
            json={
                "model": "fast",
                "stream": True,
                "bypass_cache": True,
                "messages": [{"role": "user", "content": "Stream tokens immediately without buffering."}],
            },
        ) as s_resp:
            assert s_resp.status_code == 200
            async for line in s_resp.aiter_lines():
                if line.startswith("data: "):
                    chunks.append(line)
        assert len(chunks) >= 3 and chunks[-1] == "data: [DONE]"
        print(f"[PASS] 8. Unbuffered SSE stream delivered {len(chunks)} chunks ending in [DONE].")

        # 9. Budget exhaustion rejection (402)
        for _ in range(5):
            r_b = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": LOWBUDGET_KEY},
                json={
                    "model": "gpt-4o",
                    "bypass_cache": True,
                    "messages": [{"role": "user", "content": "Generate a long explanation " * 20}],
                },
            )
            if r_b.status_code == 402:
                break
        assert r_b.status_code == 402
        print("[PASS] 9. Monthly USD budget exhaustion enforced with 402.")

    print("\nALL SMOKE TESTS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    asyncio.run(main())
