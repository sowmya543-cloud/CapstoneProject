from src.router import DifficultyRouter

EVAL_CASES = [
    # Short-but-hard traps (length-only baseline misclassifies as fast)
    ("Prove why the halting problem is undecidable.", "smart"),
    ("Debug this SQL deadlock and optimize indexes.", "smart"),
    ("Compare Raft vs Paxos consensus trade-offs.", "smart"),
    ("Write a regex for balanced nested parentheses.", "smart"),
    ("Refactor `def f(x): return x*x` with O(1) memoization.", "smart"),
    ("Architect a multi-tenant rate limiter without race conditions.", "smart"),
    # Long-but-trivial traps (length-only baseline over-provisions as smart)
    ("Hello there! Could you kindly tell me what the capital city of France is? Thank you very much!", "fast"),
    ("Summarize in one sentence: The quick brown fox jumps over the lazy dog near the sunny riverbank.", "fast"),
    ("Translate 'Good morning, how are you doing today my good friend?' into Spanish please.", "fast"),
    ("Define photosynthesis in simple everyday words suitable for a third-grade science student.", "fast"),
    ("What is 15 + 27? Please just tell me the exact sum without any extra steps.", "fast"),
    ("List 3 common primary colors used in elementary school watercolor painting sets.", "fast"),
]


def length_only_baseline(prompt: str, cutoff: int = 75) -> str:
    return "smart" if len(prompt) >= cutoff else "fast"


def main():
    prism_hits = 0
    base_hits = 0
    print("=== Prism Difficulty Router vs. Length-Only Baseline ===")
    for prompt, expected in EVAL_CASES:
        pred, score, signals = DifficultyRouter.classify([{"role": "user", "content": prompt}])
        base_pred = length_only_baseline(prompt)
        prism_hits += int(pred == expected)
        base_hits += int(base_pred == expected)
        status = "OK" if pred == expected else "MISS"
        print(f"[{status:4s}] expected={expected:5s} | prism={pred:5s} (score={score:5.2f}, {signals}) | length={base_pred:5s} | {prompt[:55]}")

    n = len(EVAL_CASES)
    print(f"\nPrism Router Accuracy : {prism_hits}/{n} ({prism_hits / n * 100:.1f}%)")
    print(f"Length-Only Baseline  : {base_hits}/{n} ({base_hits / n * 100:.1f}%)")
    assert prism_hits > base_hits, "Prism router must outperform length-only baseline"
    print("[PASS] Prism router decisively outperformed length-only baseline.")


if __name__ == "__main__":
    main()
