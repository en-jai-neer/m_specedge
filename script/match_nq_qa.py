"""
Match Spec-Bench `qa` prompts to the full Natural Questions dataset
(google-research-datasets/natural_questions), streaming so we don't pay the
full disk cost. Saves a lookup file that score_specbench.py can use.

Usage (sets HF_HOME to scratch automatically):
  python3 script/match_nq_qa.py
  # writes data/specbench_qa_nq_answers.json

Then re-score with the new lookup:
  python3 script/score_specbench.py --answers ... (auto-uses the file)
"""

import json
import os
import re
import sys
from pathlib import Path

# Redirect HF cache before importing datasets
os.environ.setdefault("HF_HOME", "/home/hice1/jjain47/scratch/hf_cache")
Path(os.environ["HF_HOME"]).mkdir(parents=True, exist_ok=True)

from datasets import load_dataset


SPECBENCH_FILE = Path("data/specbench_prompts.jsonl")
OUT_FILE = Path("data/specbench_qa_nq_answers.json")


def norm(s):
    s = s.lower().strip().rstrip("?").strip()
    s = re.sub(r"[^\w\s]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s


def collect_short_answers(annotations):
    """Flatten all annotators' short_answers texts into a unique list."""
    out = []
    for ann in annotations.get("short_answers", []):
        for t in ann.get("text", []):
            t = t.strip()
            if t and t not in out:
                out.append(t)
    return out


def main():
    # Targets
    qa_items = [
        json.loads(l) for l in open(SPECBENCH_FILE)
        if json.loads(l)["category"] == "qa"
    ]
    targets = {norm(q["turns"][0]): q["question_id"] for q in qa_items}
    print(f"Spec-Bench qa: {len(qa_items)} prompts, "
          f"{len(targets)} unique normalized")

    matches = {}  # qid -> {"question": ..., "answers": [...]}

    def save():
        OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        # Use string keys for JSON
        with open(OUT_FILE, "w") as f:
            json.dump({str(k): v for k, v in matches.items()}, f, indent=2)

    splits_to_scan = os.environ.get("MATCH_SPLITS", "validation,train").split(",")
    for split in splits_to_scan:
        if len(matches) == len(targets):
            break
        print(f"\n--- streaming split={split} ---")
        ds = load_dataset(
            "google-research-datasets/natural_questions",
            "default", split=split, streaming=True,
        )
        scanned = 0
        new = 0
        for ex in ds:
            scanned += 1
            qtext = ex["question"]["text"]
            n = norm(qtext)
            if n in targets:
                qid = targets[n]
                if qid not in matches:
                    answers = collect_short_answers(ex["annotations"])
                    if answers:  # only count as a match if we have answers
                        matches[qid] = {
                            "question": qtext,
                            "answers": answers,
                            "from_split": split,
                        }
                        new += 1
                        print(f"  [{scanned:>7}] +match qid={qid} "
                              f"-> {answers[:2]}{'...' if len(answers)>2 else ''}",
                              flush=True)
                        # Save incrementally so Ctrl-C doesn't lose progress
                        save()
                        if len(matches) == len(targets):
                            break
            if scanned % 500 == 0:
                print(f"  scanned={scanned}  matched={len(matches)}/{len(targets)}  "
                      f"({split})", flush=True)
        print(f"  split done: scanned={scanned}, new matches: {new}, "
              f"total: {len(matches)}/{len(targets)}")

    print(f"\nFinal: {len(matches)}/{len(targets)} matched")

    # Note any unmatched
    matched_qids = set(matches)
    unmatched = [q for q in qa_items if q["question_id"] not in matched_qids]
    if unmatched:
        print(f"Unmatched ({len(unmatched)}):")
        for q in unmatched[:10]:
            print(f"  qid={q['question_id']}: {q['turns'][0]!r}")
        if len(unmatched) > 10:
            print(f"  ... +{len(unmatched)-10} more")

    save()
    print(f"\nSaved -> {OUT_FILE}")


if __name__ == "__main__":
    main()
