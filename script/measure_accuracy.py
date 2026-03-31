"""
Compare output quality across different modes.
Runs same prompts with SpecEdge (reference) and reads generated outputs from logs.

Usage: python3 script/measure_accuracy.py -r result/specedge_baseline -t result/specedge_probe
"""

import argparse
import re
from pathlib import Path


def extract_generations(log_path: Path):
    """Extract generated sequences from client log."""
    generations = {}
    current_req = None
    capturing = False
    current_text = []

    with open(log_path) as f:
        for line in f:
            # Match "Generating sequence req_idx=N"
            m = re.search(r"Generating sequence req_idx=(\d+)", line)
            if m:
                current_req = int(m.group(1))
                capturing = False
                current_text = []

            # Match "Generated sequence:"
            if "Generated sequence:" in line:
                capturing = True
                continue

            # Match "Finished generating" or next "Request"
            if capturing and ("Finished generating" in line or "Request " in line):
                if current_req is not None and current_text:
                    generations[current_req] = "\n".join(current_text).strip()
                capturing = False
                current_text = []
                continue

            if capturing:
                # Strip timestamp prefix if present
                text = re.sub(r"^\d{2}:\d{2}:\d{2}\.\d+ \w+\s+", "", line.rstrip())
                current_text.append(text)

    return generations


def compare(ref_gens, test_gens):
    """Compare test generations against reference."""
    common = set(ref_gens.keys()) & set(test_gens.keys())
    if not common:
        print("No common req_idx found!")
        return

    total_ref_tokens = 0
    total_match_tokens = 0
    exact_match = 0

    for req_idx in sorted(common):
        ref = ref_gens[req_idx]
        test = test_gens[req_idx]

        ref_tokens = ref.split()
        test_tokens = test.split()

        # Token-level match (up to min length)
        min_len = min(len(ref_tokens), len(test_tokens))
        matches = sum(1 for i in range(min_len) if ref_tokens[i] == test_tokens[i])

        total_ref_tokens += len(ref_tokens)
        total_match_tokens += matches

        if ref == test:
            exact_match += 1

    token_match = total_match_tokens / total_ref_tokens * 100 if total_ref_tokens > 0 else 0
    exact_pct = exact_match / len(common) * 100

    print(f"Common queries: {len(common)}")
    print(f"Token-level match: {token_match:.1f}%")
    print(f"Exact match: {exact_pct:.1f}% ({exact_match}/{len(common)})")
    print(f"Avg ref length: {total_ref_tokens/len(common):.0f} tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--reference", required=True, help="Reference result dir (full SpecEdge)")
    parser.add_argument("-t", "--test", required=True, help="Test result dir (probe/edge-only)")
    args = parser.parse_args()

    ref_log = Path(args.reference) / "client_0.log"
    test_log = Path(args.test) / "client_0.log"

    print(f"Reference: {ref_log}")
    print(f"Test: {test_log}")
    print()

    ref_gens = extract_generations(ref_log)
    test_gens = extract_generations(test_log)

    print(f"Reference generations: {len(ref_gens)}")
    print(f"Test generations: {len(test_gens)}")
    print()

    compare(ref_gens, test_gens)
