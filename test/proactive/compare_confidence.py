"""
Compare confidence score distributions across different draft models.
Reads the proactive confidence scores from client logs.
"""

import sys
import re
from pathlib import Path
from collections import defaultdict

def extract_confidence_scores(log_path):
    """Extract confidence scores from client log."""
    scores = []
    pattern = re.compile(r"Confidence ([-\d.]+) below threshold")
    # Also try the other format
    pattern2 = re.compile(r"Confidence ([-\d.]+) < threshold")

    with open(log_path) as f:
        for line in f:
            m = pattern.search(line) or pattern2.search(line)
            if m:
                scores.append(float(m.group(1)))
    return scores


def print_stats(name, scores):
    if not scores:
        print(f"\n{name}: No confidence scores found")
        return

    import statistics
    scores.sort()

    print(f"\n{'='*60}")
    print(f"{name} ({len(scores)} samples)")
    print(f"{'='*60}")
    print(f"  Mean:   {statistics.mean(scores):.3f}")
    print(f"  Median: {statistics.median(scores):.3f}")
    print(f"  Std:    {statistics.stdev(scores):.3f}")
    print(f"  Min:    {min(scores):.3f}")
    print(f"  Max:    {max(scores):.3f}")

    # Percentiles
    n = len(scores)
    for p in [10, 25, 50, 75, 90]:
        idx = int(n * p / 100)
        print(f"  P{p:>2}:    {scores[idx]:.3f}")

    # Distribution buckets
    print(f"\n  Distribution:")
    buckets = [
        ("  > -0.1", lambda s: s > -0.1),
        ("  -0.3 ~ -0.1", lambda s: -0.3 <= s < -0.1),
        ("  -0.5 ~ -0.3", lambda s: -0.5 <= s < -0.3),
        ("  -1.0 ~ -0.5", lambda s: -1.0 <= s < -0.5),
        ("  -2.0 ~ -1.0", lambda s: -2.0 <= s < -1.0),
        ("  -3.0 ~ -2.0", lambda s: -3.0 <= s < -2.0),
        ("  < -3.0", lambda s: s < -3.0),
    ]
    for label, cond in buckets:
        count = sum(1 for s in scores if cond(s))
        pct = count / n * 100
        bar = "#" * int(pct / 2)
        print(f"    {label:>15}: {count:>5} ({pct:>5.1f}%) {bar}")


if __name__ == "__main__":
    # Find all client logs with confidence data
    result_dirs = {
        "1.7B FP16": "specedge_proactive_changed_neg_0.3_new_new_new_new_adaptive_deduction_jetson",
        "1.7B Int8": "specedge_proactive_changed_neg_0.3_new_new_new_new_adaptive_deduction_jetson_gptq",
        "0.6B FP16": "specedge_proactive_changed_neg_0.3_new_new_new_new_adaptive_deduction_jetson_0.6B",
        "0.6B Int8": "specedge_proactive_changed_neg_0.3_new_new_new_new_adaptive_deduction_jetson_0.6B_gptq",
    }

    base_path = Path("/nethome/cahn45/USERSCRATCH/specedge/result/demo")

    for name, dirname in result_dirs.items():
        log_path = base_path / dirname / "client_0.log"
        if log_path.exists():
            scores = extract_confidence_scores(log_path)
            print_stats(name, scores)
        else:
            print(f"\n{name}: log not found at {log_path}")
