import asyncio
import json
import time
import aiosqlite
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple


@dataclass
class TenantRecord:
    virtual_key: str
    team_name: str
    rpm_limit: int
    monthly_budget_usd: float
    allowed_models: List[str]


class GatewayStore:
    """
    Persistent SQLite store + atomic asyncio concurrency guard for:
    - Virtual key authentication & model allowlists
    - Sliding-window per-minute rate limiting (zero over-admission under burst)
    - Monthly USD spend & in-flight budget reservation
    - Request logs & usage summary reporting
    - Persistent semantic cache entries
    """

    def __init__(self, db_path: str, seed_tenants: List[dict]):
        self.db_path = db_path
        self.seed_tenants = seed_tenants
        self.tenants: Dict[str, TenantRecord] = {}
        self._lock = asyncio.Lock()
        self._rpm_windows: Dict[str, deque] = {}
        self._monthly_spend: Dict[str, float] = {}
        self._reserved_spend: Dict[str, float] = {}

    async def initialize(self):
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS virtual_keys (
                    virtual_key TEXT PRIMARY KEY,
                    team_name TEXT NOT NULL,
                    rpm_limit INTEGER NOT NULL,
                    monthly_budget_usd REAL NOT NULL,
                    allowed_models_json TEXT NOT NULL
                )
            """)
            await db.execute("""
                CREATE TABLE IF NOT EXISTS request_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    virtual_key TEXT NOT NULL,
                    team_name TEXT NOT NULL,
                    requested_model TEXT NOT NULL,
                    resolved_model TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    difficulty TEXT NOT NULL,
                    status_code INTEGER NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    cache_status TEXT NOT NULL,
                    fallback_used INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    error_type TEXT
                )
            """)
            await db.execute("""
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    virtual_key TEXT NOT NULL,
                    prompt_text TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    model TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
            """)

            for t in self.seed_tenants:
                await db.execute(
                    """
                    INSERT OR IGNORE INTO virtual_keys
                    (virtual_key, team_name, rpm_limit, monthly_budget_usd, allowed_models_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        t["virtual_key"],
                        t["team_name"],
                        int(t["rpm_limit"]),
                        float(t["monthly_budget_usd"]),
                        json.dumps(t["allowed_models"]),
                    ),
                )
            await db.commit()

            async with db.execute("SELECT * FROM virtual_keys") as cur:
                async for row in cur:
                    vk = row[0]
                    self.tenants[vk] = TenantRecord(
                        virtual_key=vk,
                        team_name=row[1],
                        rpm_limit=int(row[2]),
                        monthly_budget_usd=float(row[3]),
                        allowed_models=json.loads(row[4]),
                    )
                    self._rpm_windows.setdefault(vk, deque())
                    self._monthly_spend.setdefault(vk, 0.0)
                    self._reserved_spend.setdefault(vk, 0.0)

            month_prefix = datetime.now(timezone.utc).strftime("%Y-%m")
            async with db.execute(
                "SELECT virtual_key, COALESCE(SUM(cost_usd), 0.0) FROM request_logs WHERE timestamp LIKE ? GROUP BY virtual_key",
                (f"{month_prefix}%",),
            ) as cur:
                async for row in cur:
                    if row[0] in self._monthly_spend:
                        self._monthly_spend[row[0]] = float(row[1])

    async def admit(
        self, virtual_key: str, requested_model: str, reserve_usd: float = 0.0002
    ) -> Tuple[bool, int, str, str, Optional[TenantRecord]]:
        """
        Returns (allowed, http_status, error_code, detail_message, tenant_record).
        Distinct error types: invalid_key (401), model_not_allowed (403),
        rate_limited (429), budget_exhausted (402).
        """
        async with self._lock:
            tenant = self.tenants.get(virtual_key)
            if not tenant:
                return False, 401, "invalid_key", "Invalid or missing virtual key.", None

            if requested_model not in tenant.allowed_models:
                return (
                    False,
                    403,
                    "model_not_allowed",
                    f"Model '{requested_model}' is not allowlisted for team '{tenant.team_name}'.",
                    tenant,
                )

            now = time.monotonic()
            win = self._rpm_windows[virtual_key]
            while win and (now - win[0]) >= 60.0:
                win.popleft()

            if len(win) >= tenant.rpm_limit:
                return (
                    False,
                    429,
                    "rate_limited",
                    f"RPM limit ({tenant.rpm_limit}/min) exceeded for team '{tenant.team_name}'.",
                    tenant,
                )

            spent = self._monthly_spend[virtual_key]
            reserved = self._reserved_spend[virtual_key]
            if (spent + reserved + reserve_usd) > tenant.monthly_budget_usd:
                return (
                    False,
                    402,
                    "budget_exhausted",
                    f"Monthly budget exhausted (${spent:.6f} spent of ${tenant.monthly_budget_usd:.4f} limit).",
                    tenant,
                )

            win.append(now)
            self._reserved_spend[virtual_key] += reserve_usd
            return True, 200, "ok", "Admitted", tenant

    async def record_completion(
        self,
        virtual_key: str,
        team_name: str,
        requested_model: str,
        resolved_model: str,
        provider: str,
        difficulty: str,
        status_code: int,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        cache_status: str,
        fallback_used: bool,
        latency_ms: float,
        reserved_usd: float = 0.0,
        error_type: Optional[str] = None,
    ):
        if virtual_key in self._monthly_spend:
            async with self._lock:
                self._reserved_spend[virtual_key] = max(0.0, self._reserved_spend[virtual_key] - reserved_usd)
                self._monthly_spend[virtual_key] += cost_usd

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO request_logs (
                    timestamp, virtual_key, team_name, requested_model, resolved_model,
                    provider, difficulty, status_code, prompt_tokens, completion_tokens,
                    cost_usd, cache_status, fallback_used, latency_ms, error_type
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    virtual_key,
                    team_name,
                    requested_model,
                    resolved_model,
                    provider,
                    difficulty,
                    status_code,
                    prompt_tokens,
                    completion_tokens,
                    cost_usd,
                    cache_status,
                    1 if fallback_used else 0,
                    latency_ms,
                    error_type,
                ),
            )
            await db.commit()

    async def get_usage_summary(self) -> dict:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                """
                SELECT
                    virtual_key,
                    team_name,
                    COUNT(*) as total_requests,
                    SUM(CASE WHEN status_code = 200 THEN 1 ELSE 0 END) as ok_requests,
                    SUM(CASE WHEN cache_status = 'HIT' THEN 1 ELSE 0 END) as cache_hits,
                    SUM(CASE WHEN fallback_used = 1 THEN 1 ELSE 0 END) as fallbacks,
                    COALESCE(SUM(prompt_tokens), 0) as prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) as completion_tokens,
                    COALESCE(SUM(cost_usd), 0.0) as total_cost_usd,
                    COALESCE(AVG(latency_ms), 0.0) as avg_latency_ms
                FROM request_logs
                GROUP BY virtual_key, team_name
                """
            ) as cur:
                by_key = [dict(r) for r in await cur.fetchall()]

            async with db.execute("SELECT * FROM request_logs ORDER BY id DESC LIMIT 50") as cur:
                recent = [dict(r) for r in await cur.fetchall()]

        tenants_overview = []
        for vk, t in self.tenants.items():
            tenants_overview.append({
                "virtual_key": vk,
                "team_name": t.team_name,
                "rpm_limit": t.rpm_limit,
                "active_rpm": len(self._rpm_windows.get(vk, [])),
                "monthly_budget_usd": t.monthly_budget_usd,
                "spent_usd": round(self._monthly_spend.get(vk, 0.0), 6),
                "remaining_usd": round(max(0.0, t.monthly_budget_usd - self._monthly_spend.get(vk, 0.0)), 6),
            })

        return {
            "tenants": tenants_overview,
            "by_key": by_key,
            "recent_requests": recent,
        }
