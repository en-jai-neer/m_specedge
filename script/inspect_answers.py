"""
Inspect answer JSONL files: token stats + thinking-mode sanity check.

Usage:
  python3 script/inspect_answers.py \
    --answers result/answers/qwen3_1.7b.jsonl \
    --answers result/answers/qwen3_1.7b_think.jsonl \
    --tokenizer Qwen/Qwen3-1.7B
"""

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def fmt(x):
    return f"{x:>7.1f}" if isinstance(x, float) else f"{x:>7}"


def stats(values):
    if not values:
        return {"n": 0, "mean": 0, "median": 0, "min": 0, "max": 0,
                "p95": 0, "total": 0}
    s = sorted(values)
    return {
        "n": len(values),
        "mean": st.mean(values),
        "median": st.median(values),
        "min": min(values),
        "max": max(values),
        "p95": s[max(0, int(0.95 * len(s)) - 1)],
        "total": sum(values),
    }


def inspect(path, tokenizer):
    records = load(path)
    print(f"\n=== {path} ===")
    print(f"  records: {len(records)}")

    # Sanity: errors, empties, leftover thinking
    errors = [r for r in records if r["answer"].startswith("<<ERROR")]
    empties = [r for r in records if not r["answer"].strip()]
    has_open_think = [r for r in records if "<think>" in r["answer"]]
    has_close_think = [r for r in records if "</think>" in r["answer"]]
    print(f"  errors:                   {len(errors)}")
    print(f"  empty answers:            {len(empties)}")
    print(f"  contain '<think>' (likely truncated mid-think): {len(has_open_think)}")
    print(f"  contain '</think>' (strip missed something):    {len(has_close_think)}")

    # Token counts of saved answer text (post-strip)
    answer_token_counts = []
    per_cat = defaultdict(list)
    for r in records:
        ids = tokenizer.encode(r["answer"], add_special_tokens=False)
        answer_token_counts.append(len(ids))
        per_cat[r["category"]].append(len(ids))

    overall = stats(answer_token_counts)
    print(f"\n  Answer token stats (post-strip):")
    print(f"    total : {overall['total']:>9,}")
    print(f"    n     : {overall['n']:>9}")
    print(f"    mean  : {overall['mean']:>9.1f}")
    print(f"    median: {overall['median']:>9.1f}")
    print(f"    min   : {overall['min']:>9}")
    print(f"    max   : {overall['max']:>9}")
    print(f"    p95   : {overall['p95']:>9}")

    print(f"\n  Per-category token stats:")
    print(f"    {'category':<16} {'n':>4} {'mean':>7} {'median':>7} {'min':>5} {'max':>6} {'total':>9}")
    for cat in sorted(per_cat):
        s = stats(per_cat[cat])
        print(f"    {cat:<16} {s['n']:>4} {s['mean']:>7.1f} {s['median']:>7.1f} "
              f"{s['min']:>5} {s['max']:>6} {s['total']:>9,}")

    return {
        "path": path,
        "n_records": len(records),
        "errors": len(errors),
        "empty": len(empties),
        "with_open_think": len(has_open_think),
        "with_close_think": len(has_close_think),
        "tokens": overall,
        "per_category": {k: stats(v) for k, v in per_cat.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--answers", action="append", required=True)
    p.add_argument("--tokenizer", default="Qwen/Qwen3-1.7B")
    p.add_argument("--output", default=None)
    args = p.parse_args()

    from transformers import AutoTokenizer
    print(f"Loading tokenizer: {args.tokenizer}")
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    results = [inspect(path, tok) for path in args.answers]

    if len(args.answers) > 1:
        print("\n=== Side-by-side mean answer tokens (post-strip) ===")
        cats = sorted({c for r in results for c in r["per_category"]})
        head = f"  {'category':<16}  " + "  ".join(
            f"{Path(r['path']).stem:>20}" for r in results)
        print(head)
        for c in cats:
            row = f"  {c:<16}  "
            for r in results:
                s = r["per_category"].get(c)
                row += f"{(s['mean'] if s else 0):>20.1f}  "
            print(row)
        row = f"  {'OVERALL':<16}  "
        for r in results:
            row += f"{r['tokens']['mean']:>20.1f}  "
        print(row)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nSaved -> {args.output}")
