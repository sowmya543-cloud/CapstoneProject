import re
from typing import List, Tuple


class DifficultyRouter:
    """
    Multi-signal prompt difficulty classifier for the `auto` alias.
    Deliberately outperforms length-only baselines on short-but-hard
    and long-but-trivial evaluation traps.
    """

    REASONING_VERBS = re.compile(
        r"\b(prove|theorem|undecidable|architect|trade-?offs?|optimize|debug|refactor|"
        r"root cause|step[- ]by[- ]step|distributed|consensus|deadlock|big-?o|"
        r"complexity|security|vulnerability|compare and contrast|edge cases?|"
        r"sql|indexes|regex|memoization|concurrency)\b",
        re.IGNORECASE,
    )
    COMPLEXITY_CLASS_PATTERNS = re.compile(
        r"\b(p\s*!=\s*np|p\s*vs\.?\s*np|np-?(complete|hard)|halting\s+problem)\b",
        re.IGNORECASE,
    )
    CODE_OR_MATH = re.compile(
        r"(```|def\s+\w+|class\s+\w+|SELECT\s+.*FROM|\$\$|\\frac|\\sum|\bO\([n1log\s\*]+\))",
        re.IGNORECASE,
    )
    TRIVIAL_INTENT = re.compile(
        r"^\s*(hi|hello|hey|define|what is|who is|when was|translate|summarize in one sentence|"
        r"convert|capital of|synonym for|list \d+)\b",
        re.IGNORECASE,
    )

    @classmethod
    def classify(cls, messages: List[dict]) -> Tuple[str, float, List[str]]:
        user_msgs = [m for m in messages if m.get("role") == "user"]
        last_text = ""
        if user_msgs:
            raw = user_msgs[-1].get("content", "")
            last_text = raw if isinstance(raw, str) else str(raw)

        score = 0.0
        reasons: List[str] = []

        reasoning_matches = cls.REASONING_VERBS.findall(last_text)
        has_complexity_class = bool(cls.COMPLEXITY_CLASS_PATTERNS.search(last_text))
        has_code_or_math = bool(cls.CODE_OR_MATH.search(last_text))

        if reasoning_matches:
            unique_hits = len({m.lower() for m in reasoning_matches})
            score += min(0.60, 0.30 * unique_hits)
            reasons.append(f"reasoning_terms:{unique_hits}")

        if has_complexity_class:
            score += 0.45
            reasons.append("complexity_class")

        if has_code_or_math:
            score += 0.45
            reasons.append("code_or_formal_math")

        if last_text.count("?") >= 2 or len(re.findall(r"(^|\n)\s*(\d+\.|-|\*)\s+", last_text)) >= 2:
            score += 0.30
            reasons.append("multi_constraint")

        if len(user_msgs) >= 3:
            score += 0.20
            reasons.append("multi_turn_depth")

        if (
            cls.TRIVIAL_INTENT.search(last_text)
            and not reasoning_matches
            and not has_complexity_class
            and not has_code_or_math
        ):
            score -= 0.35
            reasons.append("trivial_lookup_dampener")

        if len(last_text) > 2000:
            score += 0.20
            reasons.append("extreme_context_length")

        tier = "smart" if score >= 0.40 else "fast"
        return tier, round(score, 3), reasons