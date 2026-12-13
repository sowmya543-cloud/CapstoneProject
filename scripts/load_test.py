import asyncio
import time
import httpx
import os

BASE_URL = os.getenv(
    "PRISM_BASE_URL",
    os.getenv("BASE_URL", "https://capstoneproject-v60y.onrender.com"),
)

#BASE_URL = "https://capstoneproject-v60y.onrender.com/"
BURST_KEY = "Bearer sk-prism-demo-burst"  # Configured with rpm_limit = 5


async def send_one(client: httpx.AsyncClient, i: int) -> tuple[int, float]:
    t0 = time.perf_counter()
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": BURST_KEY},
        json={
            "model": "fast",
            "bypass_cache": True,
            "messages": [{"role": "user", "content": f"Concurrent request #{i}"}],
        },
    )
    return resp.status_code, (time.perf_counter() - t0) * 1000.0


async def main():
    total_requests = 25
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=15.0) as client:
        results = await asyncio.gather(*(send_one(client, i) for i in range(total_requests)))

    statuses = [r[0] for r in results]
    latencies = sorted(r[1] for r in results)
    admitted = sum(1 for s in statuses if s == 200)
    rejected_429 = sum(1 for s in statuses if s == 429)

    print("=== Concurrent Load & Over-Admission Report ===")
    print(f"Total Concurrent Requests : {total_requests}")
    print(f"Tenant RPM Limit          : 5")
    print(f"Admitted (HTTP 200)       : {admitted}")
    print(f"Rate-Limited (HTTP 429)   : {rejected_429}")
    print(f"P50 Latency               : {latencies[len(latencies)//2]:.2f} ms")
    print(f"P95 Latency               : {latencies[int(len(latencies)*0.95)]:.2f} ms")

    assert admitted <= 5, f"OVER-ADMISSION FAILURE: {admitted} requests admitted for RPM limit 5!"
    print("[PASS] Zero over-admission confirmed under concurrent load.")


if __name__ == "__main__":
    asyncio.run(main())
