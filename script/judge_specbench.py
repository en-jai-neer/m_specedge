"""
Run an LLM judge over an answers JSONL produced by generate_specbench.py.

For every record we ask the judge whether the candidate answer is correct.
The reference from data/specbench_prompts.jsonl is included in the judge
prompt when available (translation/summarization/math_reasoning/rag and most
mt-bench categories). For qa we have no embedded reference, so the judge
relies on its own knowledge.

Output: result/judgments/<answers-stem>__by__<judge-tag>.jsonl with one
line per record:
    {"question_id", "category", "verdict": "CORRECT"|"INCORRECT", "raw"}

Usage (judge with local SGLang Qwen3-14B):
  python3 script/judge_specbench.py \\
      --answers result/answers/qwen3_1.7b.jsonl \\
      --judge-url http://localhost:8001/v1 \\
      --judge-model Qwen/Qwen3-14B \\
      --judge-tag qwen3_14b
"""

import argparse
import asyncio
import json
import os
import re
from pathlib import Path

import httpx


SPECBENCH_FILE = Path("data/specbench_prompts.jsonl")
OUT_DIR = Path("result/judgments")


def load_specbench_index():
    idx = {}
    with open(SPECBENCH_FILE) as f:
        for line in f:
            d = json.loads(line)
            idx[d["question_id"]] = d
    return idx


def load_answers(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def reference_text(sb_record):
    """Flatten the spec-bench reference field to a single string for the judge.
    Returns None if not available."""
    if "reference" not in sb_record:
        return None
    ref = sb_record["reference"]
    parts = []
    for item in ref if isinstance(ref, list) else [ref]:
        if isinstance(item, list):
            parts.extend(str(x) for x in item)
        else:
            parts.append(str(item))
    text = "\n- ".join(p for p in parts if p)
    return ("- " + text) if text else None


def build_judge_prompt(question, answer, reference, category):
    """Category-aware CORRECT/INCORRECT judging prompt."""
    intro_by_cat = {
        "translation": (
            "You are evaluating a German-to-English translation. "
            "Mark CORRECT if the candidate translation is faithful and "
            "accurate (minor stylistic differences are OK). Mark INCORRECT "
            "if it omits content, mistranslates, or hallucinates."
        ),
        "summarization": (
            "You are evaluating a news summary. Mark CORRECT if the "
            "candidate summary faithfully captures the main points of the "
            "reference and contains no significant fabrications. Mark "
            "INCORRECT otherwise."
        ),
        "math_reasoning": (
            "You are evaluating a grade-school math answer. Mark CORRECT "
            "iff the candidate's final numeric answer matches the reference. "
            "Reasoning steps don't need to match exactly."
        ),
        "qa": (
            "You are evaluating a short factual answer. Mark CORRECT if the "
            "candidate states the right entity/fact (any common variant is "
            "acceptable). Mark INCORRECT otherwise."
        ),
        "rag": (
            "You are evaluating a retrieval-augmented answer. Mark CORRECT "
            "if the candidate covers the key reference points listed below "
            "(loose paraphrase is fine). Mark INCORRECT if it misses most of "
            "them or fabricates."
        ),
    }
    intro = intro_by_cat.get(
        category,
        "You are evaluating an open-ended answer. Mark CORRECT if the "
        "answer is helpful, relevant, accurate, and reasonably complete; "
        "INCORRECT if it is wrong, irrelevant, or empty."
    )

    parts = [
        intro,
        "",
        "Respond with EXACTLY one token: CORRECT or INCORRECT. No "
        "explanation, no punctuation.",
        "",
        f"[Question]\n{question}",
    ]
    if reference:
        parts.append(f"\n[Reference]\n{reference}")
    parts.append(f"\n[Candidate answer]\n{answer}")
    parts.append("\nVerdict:")
    return "\n".join(parts)


async def judge_one(client, sem, args, q_id, category, prompt):
    async with sem:
        body = {
            "model": args.judge_model,
            "messages": [{"role": "user", "content": prompt + " /no_think"}],
            "max_tokens": args.judge_max_tokens,
            "temperature": 0.0,
        }
        for attempt in range(args.retries):
            try:
                r = await client.post(
                    f"{args.judge_url}/chat/completions",
                    json=body,
                    timeout=args.timeout,
                    headers={"Authorization": f"Bearer {args.judge_key or 'EMPTY'}"},
                )
                r.raise_for_status()
                text = r.json()["choices"][0]["message"]["content"]
                if "</think>" in text:
                    text = text.split("</think>", 1)[1]
                t = text.strip().upper()
                if t.startswith("CORRECT"):
                    return "CORRECT", text.strip()
                if t.startswith("INCORRECT"):
                    return "INCORRECT", text.strip()
                # Loose extraction
                if "INCORRECT" in t:
                    return "INCORRECT", text.strip()
                if "CORRECT" in t:
                    return "CORRECT", text.strip()
                return "UNPARSED", text.strip()
            except Exception as e:
                if attempt == args.retries - 1:
                    return "ERROR", f"<<{e}>>"
                await asyncio.sleep(1.5 * (attempt + 1))


async def run(args):
    sb_index = load_specbench_index()
    answers = load_answers(args.answers)
    print(f"Loaded {len(answers)} answers from {args.answers}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(args.answers).stem
    out_path = OUT_DIR / f"{stem}__by__{args.judge_tag}.jsonl"

    done = set()
    if out_path.exists() and not args.overwrite:
        with open(out_path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["question_id"])
                except Exception:
                    pass
        answers = [a for a in answers if a["question_id"] not in done]
        print(f"Resuming: {len(done)} done, {len(answers)} remaining -> {out_path}")
        mode = "a"
    else:
        mode = "w"

    sem = asyncio.Semaphore(args.concurrency)
    completed = 0
    out = open(out_path, mode)
    write_lock = asyncio.Lock()

    try:
        async with httpx.AsyncClient() as client:
            async def _do(rec):
                nonlocal completed
                sb = sb_index[rec["question_id"]]
                ref = reference_text(sb)
                question = sb["turns"][0]
                prompt = build_judge_prompt(
                    question, rec["answer"], ref, rec["category"]
                )
                verdict, raw = await judge_one(
                    client, sem, args, rec["question_id"],
                    rec["category"], prompt,
                )
                row = {
                    "question_id": rec["question_id"],
                    "category": rec["category"],
                    "verdict": verdict,
                    "raw": raw,
                }
                async with write_lock:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    completed += 1
                    if completed % 20 == 0:
                        print(f"  [{completed}/{len(answers)}] judged")

            await asyncio.gather(*(_do(a) for a in answers))
    finally:
        out.close()

    print(f"\nWrote {completed} verdicts -> {out_path}")
    return out_path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--answers", required=True,
                   help="Path to answers JSONL from generate_specbench.py")
    p.add_argument("--judge-url", default="http://localhost:8001/v1")
    p.add_argument("--judge-model", required=True,
                   help="Model name as known to the judge endpoint, "
                        "e.g. Qwen/Qwen3-14B")
    p.add_argument("--judge-tag", required=True,
                   help="Short tag used in output filename, e.g. qwen3_14b")
    p.add_argument("--judge-key", default=None,
                   help="API key (default: env OPENAI_API_KEY or 'EMPTY')")
    p.add_argument("--judge-max-tokens", type=int, default=16)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    asyncio.run(run(args))
