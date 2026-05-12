"""
Generate answers for Spec-Bench prompts via an OpenAI-compatible server
(SGLang / vLLM). Answers are saved as JSONL for offline scoring.

Usage:
  # 1) Start an SGLang server (separately):
  #    python -m sglang.launch_server --model Qwen/Qwen3-1.7B --port 8001
  #
  # 2) Generate:
  python3 script/generate_specbench.py --model Qwen/Qwen3-1.7B --tag qwen3_1.7b
  python3 script/generate_specbench.py --model Qwen/Qwen3-1.7B --tag qwen3_1.7b_think --thinking
  python3 script/generate_specbench.py --model Qwen/Qwen3-14B  --tag qwen3_14b

Outputs: result/answers/<tag>.jsonl with one record per prompt:
  {"question_id", "category", "prompt", "answer"}
"""

import argparse
import asyncio
import json
import os
from pathlib import Path

import httpx


SPECBENCH_FILE = Path("data/specbench_prompts.jsonl")
OUT_DIR = Path("result/answers")

MT_BENCH_CATEGORIES = {
    "writing", "roleplay", "reasoning", "math", "coding",
    "extraction", "stem", "humanities",
}


def _strip_prefix(text, prefix):
    return text[len(prefix):] if text.startswith(prefix) else text


def build_prompt(item):
    """Return the user-message text for a Spec-Bench item."""
    cat = item["category"]
    turn0 = item["turns"][0]

    if cat == "translation":
        de = _strip_prefix(turn0, "Translate German to English: ")
        return (
            "Translate the following German text to English. "
            "Reply with only the translation.\n\n"
            f"German: {de}\nEnglish:"
        )
    if cat == "summarization":
        article = _strip_prefix(turn0, "Summarize: ")
        return (
            "Summarize the following article in 2-3 sentences.\n\n"
            f"Article: {article}\n\nSummary:"
        )
    if cat == "math_reasoning":
        return (
            "Solve the following math problem step by step. "
            "Give your final numeric answer after '####'.\n\n"
            f"Question: {turn0}\n\nAnswer:"
        )
    if cat == "qa":
        return (
            "Answer the following question as briefly as possible "
            "(a few words).\n\n"
            f"Question: {turn0}\nAnswer:"
        )
    # rag prompts already contain instructions + context; mt-bench prompts
    # are open-ended — pass through unchanged.
    return turn0


def load_items(categories):
    items = []
    with open(SPECBENCH_FILE) as f:
        for line in f:
            d = json.loads(line)
            if not categories or d["category"] in categories:
                items.append(d)
    return items


async def one_request(client, args, sem, item, prompt_text):
    """Call the chat completion endpoint for a single prompt."""
    async with sem:
        # Qwen3: '/think' or '/no_think' suffix toggles thinking mode without
        # needing server-side chat_template_kwargs. Other models ignore it.
        suffix = " /think" if args.thinking else " /no_think"
        user_content = prompt_text + suffix if "qwen" in args.model.lower() else prompt_text

        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": user_content}],
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
        }
        # SGLang accepts chat_template_kwargs as an extra field for thinking mode
        if args.thinking and "qwen" in args.model.lower():
            body["chat_template_kwargs"] = {"enable_thinking": True}

        for attempt in range(args.retries):
            try:
                r = await client.post(
                    f"{args.url}/chat/completions", json=body, timeout=args.timeout
                )
                r.raise_for_status()
                data = r.json()
                text = data["choices"][0]["message"]["content"]
                # Strip <think>...</think> if the model emits it
                if "</think>" in text:
                    text = text.split("</think>", 1)[1].lstrip()
                return text
            except Exception as e:
                if attempt == args.retries - 1:
                    print(f"  [qid={item['question_id']}] giving up: {e}")
                    return f"<<ERROR: {e}>>"
                await asyncio.sleep(1.5 * (attempt + 1))


async def run(args):
    cats = set(args.categories.split(",")) if args.categories else None
    items = load_items(cats)
    print(f"Loaded {len(items)} prompts from {SPECBENCH_FILE}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{args.tag}.jsonl"
    if out_path.exists() and not args.overwrite:
        # Resume: skip question_ids that already have an answer
        done = set()
        with open(out_path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["question_id"])
                except Exception:
                    pass
        items = [it for it in items if it["question_id"] not in done]
        print(f"Resuming: {len(done)} already done, {len(items)} remaining")
        mode = "a"
    else:
        mode = "w"

    sem = asyncio.Semaphore(args.concurrency)
    completed = 0

    out = open(out_path, mode)
    write_lock = asyncio.Lock()
    try:
        async with httpx.AsyncClient() as client:

            async def _do(item):
                nonlocal completed
                prompt_text = build_prompt(item)
                answer = await one_request(client, args, sem, item, prompt_text)
                rec = {
                    "question_id": item["question_id"],
                    "category": item["category"],
                    "prompt": prompt_text,
                    "answer": answer,
                }
                async with write_lock:
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out.flush()
                    completed += 1
                    if completed % 20 == 0:
                        print(f"  [{completed}/{len(items)}] done")

            await asyncio.gather(*(_do(it) for it in items))
    finally:
        out.close()

    print(f"\nWrote {completed} answers -> {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True,
                   help="Model name as known to the SGLang/vLLM server")
    p.add_argument("--tag", required=True,
                   help="Short tag for output filename (e.g. qwen3_1.7b)")
    p.add_argument("--url", default="http://localhost:8001/v1")
    p.add_argument("--thinking", action="store_true",
                   help="Enable Qwen3 thinking mode")
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--max-tokens", dest="max_tokens", type=int, default=4096)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--categories", default="",
                   help="Comma-separated category filter (default: all). "
                        "E.g. 'translation,summarization' or 'qa'.")
    p.add_argument("--overwrite", action="store_true",
                   help="Overwrite existing output (default: resume).")
    args = p.parse_args()

    if args.thinking:
        print(f"  Note: thinking mode usually needs more tokens; "
              f"raising --max-tokens to 32768.")
        args.max_tokens = 32768

    asyncio.run(run(args))
