import asyncio
import os
import tempfile
import pytest
from src.providers import ProviderAdapterRouter
from src.router import DifficultyRouter
from src.semantic_cache import TenantSemanticCache
from src.store import GatewayStore


def test_router_traps():
    tier_hard, _, _ = DifficultyRouter.classify([{"role": "user", "content": "Prove P != NP."}])
    tier_easy, _, _ = DifficultyRouter.classify(
        [{"role": "user", "content": "Hello! Could you please define what an apple is in simple words for kids?"}]
    )
    assert tier_hard == "smart"
    assert tier_easy == "fast"


def test_cost_computation():
    pricing = {"gpt-4o-mini": {"input_per_1m": 0.15, "output_per_1m": 0.60}}
    adapter = ProviderAdapterRouter(config={}, pricing=pricing)
    cost = adapter.compute_cost("gpt-4o-mini", prompt_tokens=1000, completion_tokens=500)
    assert cost == pytest.approx(0.00045)


def test_store_and_cache_isolation():
    async def run():
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
            db_path = tf.name
        try:
            tenants = [
                {
                    "virtual_key": "sk-t1",
                    "team_name": "T1",
                    "rpm_limit": 2,
                    "monthly_budget_usd": 1.0,
                    "allowed_models": ["fast"],
                },
                {
                    "virtual_key": "sk-t2",
                    "team_name": "T2",
                    "rpm_limit": 2,
                    "monthly_budget_usd": 1.0,
                    "allowed_models": ["fast"],
                },
            ]
            store = GatewayStore(db_path, tenants)
            await store.initialize()

            # Concurrency burst of 5 against rpm_limit=2
            results = await asyncio.gather(*(store.admit("sk-t1", "fast") for _ in range(5)))
            ok_count = sum(1 for r in results if r[0])
            assert ok_count == 2

            # Cache isolation check
            cache = TenantSemanticCache(db_path=db_path, similarity_threshold=0.80)
            msg = [{"role": "user", "content": "What is Kubernetes?"}]
            await cache.store("sk-t1", msg, "Container orchestrator", "gpt-4o-mini", "openai")
            assert await cache.lookup("sk-t1", [{"role": "user", "content": "What is Kubernetes"}]) is not None
            assert await cache.lookup("sk-t2", [{"role": "user", "content": "What is Kubernetes"}]) is None
        finally:
            if os.path.exists(db_path):
                os.remove(db_path)

    asyncio.run(run())
