from collections import Counter
from dataclasses import dataclass
import math
import re
import time
from typing import Dict, List, Optional
import aiosqlite


@dataclass
class CachedResponse:
    prompt_text: str
    response_text: str
    model: str
    provider: str
    similarity: float


class TenantSemanticCache:
    """
    Per-tenant semantic similarity cache backed by SQLite persistence.
    Combines word unigrams and character n-grams via cosine similarity so
    paraphrased prompts match without cross-tenant leakage or external DLLs.
    """

    STOP_WORDS = {"the", "a", "an", "is", "are", "was", "were", "to", "of", "in", "for", "on", "at"}

    def __init__(
        self,
        db_path: str,
        enabled: bool = True,
        similarity_threshold: float = 0.60,
        ttl_seconds: int = 3600,
        max_entries_per_key: int = 500,
        ngram_min: int = 3,
        ngram_max: int = 5,
        word_weight: float = 0.75,
    ):
        self.db_path = db_path
        self.enabled = enabled
        self.threshold = similarity_threshold
        self.ttl = ttl_seconds
        self.max_entries = max_entries_per_key
        self.ngram_min = ngram_min
        self.ngram_max = ngram_max
        self.word_weight = min(max(word_weight, 0.0), 1.0)
        self._stats: Dict[str, Dict[str, int]] = {}

    @staticmethod
    def normalize_messages(messages: List[dict]) -> str:
        lines = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
            lines.append(f"{role}:{content.strip().lower()}")
        return "\n".join(lines)

    @classmethod
    def _word_unigrams(cls, text: str) -> Counter:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        filtered = [t for t in tokens if t not in cls.STOP_WORDS]
        return Counter(filtered if filtered else tokens)

    def _char_ngrams(self, text: str) -> Counter:
        cleaned = " ".join(re.findall(r"[a-z0-9 ]+", text.lower())).strip()
        counts: Counter = Counter()
        for n in range(self.ngram_min, self.ngram_max + 1):
            if len(cleaned) >= n:
                for i in range(len(cleaned) - n + 1):
                    counts[cleaned[i : i + n]] += 1
        return counts

    @staticmethod
    def _cosine_similarity(vec_a: Counter, vec_b: Counter) -> float:
        if not vec_a or not vec_b:
            return 0.0
        common_keys = set(vec_a.keys()) & set(vec_b.keys())
        if not common_keys:
            return 0.0
        dot = sum(vec_a[k] * vec_b[k] for k in common_keys)
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _combined_similarity(self, text_a: str, text_b: str) -> float:
        word_sim = self._cosine_similarity(self._word_unigrams(text_a), self._word_unigrams(text_b))
        char_sim = self._cosine_similarity(self._char_ngrams(text_a), self._char_ngrams(text_b))
        return (self.word_weight * word_sim) + ((1.0 - self.word_weight) * char_sim)

    async def lookup(
        self, virtual_key: str, messages: List[dict], temperature: float = 0.7
    ) -> Optional[CachedResponse]:
        if not self.enabled or temperature > 0.85:
            return None

        stat = self._stats.setdefault(virtual_key, {"hits": 0, "misses": 0})
        min_created = time.time() - self.ttl

        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT prompt_text, response_text, model, provider FROM semantic_cache WHERE virtual_key = ? AND created_at >= ? ORDER BY id DESC LIMIT ?",
                (virtual_key, min_created, self.max_entries),
            ) as cur:
                rows = await cur.fetchall()

        if not rows:
            stat["misses"] += 1
            return None

        query_text = self.normalize_messages(messages)
        best_idx = -1
        best_sim = -1.0

        for idx, row in enumerate(rows):
            sim = self._combined_similarity(row[0], query_text)
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_idx >= 0 and best_sim >= self.threshold:
            stat["hits"] += 1
            row = rows[best_idx]
            return CachedResponse(
                prompt_text=row[0],
                response_text=row[1],
                model=row[2],
                provider=row[3],
                similarity=round(float(best_sim), 4),
            )

        stat["misses"] += 1
        return None

    async def store(
        self,
        virtual_key: str,
        messages: List[dict],
        response_text: str,
        model: str,
        provider: str,
    ):
        if not self.enabled or not response_text.strip():
            return
        prompt_text = self.normalize_messages(messages)
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO semantic_cache (virtual_key, prompt_text, response_text, model, provider, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (virtual_key, prompt_text, response_text, model, provider, time.time()),
            )
            await db.commit()

    def get_metrics(self) -> Dict[str, dict]:
        out = {}
        total_hits = 0
        total_reqs = 0
        for vk, s in self._stats.items():
            reqs = s["hits"] + s["misses"]
            total_hits += s["hits"]
            total_reqs += reqs
            out[vk] = {
                "hits": s["hits"],
                "misses": s["misses"],
                "hit_rate_pct": round((s["hits"] / reqs * 100.0) if reqs else 0.0, 2),
            }
        out["_overall"] = {
            "hits": total_hits,
            "total_lookups": total_reqs,
            "hit_rate_pct": round((total_hits / total_reqs * 100.0) if total_reqs else 0.0, 2),
        }
        return out