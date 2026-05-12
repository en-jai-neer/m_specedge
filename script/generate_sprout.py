"""
Download SPROUT (CARROT-LLM-Routing/SPROUT) test split and save prompts as JSONL.

Output: data/sprout_test.jsonl, one record per line:
  {"key", "dataset", "dataset_level", "dataset_idx", "prompt", "golden_answer"}

Usage:
  python3 script/generate_sprout.py
"""

import json
from pathlib import Path

from datasets import load_dataset


OUT_PATH = Path("data/sprout_prompts.jsonl")
KEEP_FIELDS = ("key", "dataset", "dataset_level", "dataset_idx", "prompt", "golden_answer")


def main():
    ds = load_dataset("CARROT-LLM-Routing/SPROUT", split="test")
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        for row in ds:
            rec = {k: row[k] for k in KEEP_FIELDS}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(ds)} prompts -> {OUT_PATH}")


if __name__ == "__main__":
    main()
