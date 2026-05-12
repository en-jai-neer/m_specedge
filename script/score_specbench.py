"""
Score saved Spec-Bench answers (offline, no GPU).

Reads the answer JSONL produced by script/generate_specbench.py and computes:
  translation     -> sacreBLEU
  summarization   -> ROUGE-1/2/L
  math_reasoning  -> EM on numeric answer
  qa              -> EM (answers looked up from nq_open by question match)
  rag             -> ROUGE-1/L
  mt-bench cats   -> GPT-4 single-answer judge (1-10) if OPENAI_API_KEY set

Usage:
  python3 script/score_specbench.py --answers result/answers/qwen3_1.7b.jsonl
  python3 script/score_specbench.py --answers result/answers/qwen3_1.7b.jsonl --mt-judge

Compare multiple runs side by side:
  python3 script/score_specbench.py \\
      --answers result/answers/qwen3_1.7b.jsonl \\
      --answers result/answers/qwen3_1.7b_think.jsonl \\
      --answers result/answers/qwen3_14b.jsonl
"""

import argparse
import json
import os
import re
import string
from collections import defaultdict
from pathlib import Path

SPECBENCH_FILE = Path("data/specbench_prompts.jsonl")

MT_BENCH_CATEGORIES = {
    "writing", "roleplay", "reasoning", "math", "coding",
    "extraction", "stem", "humanities",
}

QA_JUDGE_PROMPT = (
    "You are evaluating a short factual answer. Given a question and a "
    "candidate answer, decide whether the candidate is factually correct.\n"
    "Respond with EXACTLY one token: CORRECT or INCORRECT. No explanation.\n\n"
    "Question: {question}\n"
    "Candidate answer: {answer}\n"
    "Verdict:"
)

JUDGE_PROMPT = (
    "Please act as an impartial judge and evaluate the quality of the response "
    "provided by an AI assistant to the user question displayed below. Your "
    "evaluation should consider factors such as the helpfulness, relevance, "
    "accuracy, depth, creativity, and level of detail of the response. Begin "
    "your evaluation by providing a short explanation. Be as objective as "
    "possible. After providing your explanation, you must rate the response "
    "on a scale of 1 to 10 by strictly following this format: \"[[rating]]\", "
    "for example: \"Rating: [[5]]\".\n\n"
    "[Question]\n{question}\n\n"
    "[The Start of Assistant's Answer]\n{answer}\n[The End of Assistant's Answer]"
)


# ---------- helpers ----------

def load_specbench_index():
    """question_id -> spec-bench record (for category, reference, raw turns)."""
    idx = {}
    with open(SPECBENCH_FILE) as f:
        for line in f:
            d = json.loads(line)
            idx[d["question_id"]] = d
    return idx


def load_answers(path):
    items = []
    with open(path) as f:
        for line in f:
            items.append(json.loads(line))
    return items


def normalize_qa(s):
    s = (s or "").lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ---------- scorers ----------

def score_translation(records, sb_index):
    import sacrebleu
    preds, refs = [], []
    for r in records:
        sb = sb_index[r["question_id"]]
        ref = sb["reference"][0]
        pred = r["answer"].strip().split("\n")[0].strip()
        preds.append(pred)
        refs.append(ref)
    bleu = sacrebleu.corpus_bleu(preds, [refs]).score
    return {"metric": "BLEU", "score": bleu, "n": len(preds)}


def score_summarization(records, sb_index):
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1 = r2 = rl = 0.0
    for r in records:
        ref = sb_index[r["question_id"]]["reference"][0]
        s = scorer.score(ref, r["answer"])
        r1 += s["rouge1"].fmeasure
        r2 += s["rouge2"].fmeasure
        rl += s["rougeL"].fmeasure
    n = len(records) or 1
    return {
        "metric": "ROUGE-L",
        "score": rl / n * 100,
        "rouge1": r1 / n * 100,
        "rouge2": r2 / n * 100,
        "rougeL": rl / n * 100,
        "n": len(records),
    }


def score_math_reasoning(records, sb_index):
    correct = 0
    for r in records:
        ref_text = sb_index[r["question_id"]]["reference"][0]
        m = re.search(r"####\s*(.+)", ref_text)
        gt = (m.group(1).strip().replace(",", "") if m else ref_text.strip())
        ans = r["answer"]
        hash_m = re.findall(r"(?:^|\n)####\s*(-?[\d,]+\.?\d*)", ans)
        if hash_m:
            pred = hash_m[-1].replace(",", "").strip()
        else:
            boxed = re.findall(r"boxed\{([^}]+)\}", ans)
            if boxed:
                pred = boxed[-1].replace(",", "").strip()
            else:
                nums = re.findall(r"-?[\d,]+\.?\d*", ans)
                pred = nums[-1].replace(",", "") if nums else ans.strip()
        if pred == gt:
            correct += 1
    n = len(records) or 1
    return {"metric": "EM", "score": correct / n * 100, "n": len(records),
            "correct": correct}


def _build_judge_client(judge_url, judge_key):
    """Return (OpenAI client, has_credentials)."""
    from openai import OpenAI
    base_url = judge_url or "https://api.openai.com/v1"
    api_key = judge_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
    return OpenAI(base_url=base_url, api_key=api_key), True


_NQ_LOOKUP_FILE = Path("data/specbench_qa_nq_answers.json")


def _load_qa_lookup(sb_index):
    """qid -> list[str] of acceptable answers, preferring local NQ match file."""
    qid_to_answers = {}
    if _NQ_LOOKUP_FILE.exists():
        data = json.load(open(_NQ_LOOKUP_FILE))
        for k, v in data.items():
            qid_to_answers[int(k)] = v["answers"]
    return qid_to_answers


def score_qa_em(records, sb_index):
    """NQ Exact-Match. Uses data/specbench_qa_nq_answers.json (built by
    script/match_nq_qa.py against the full Natural Questions dataset).
    Records without an entry are skipped."""
    qid_to_answers = _load_qa_lookup(sb_index)
    if not qid_to_answers:
        # Fallback to nq_open if the local file is missing
        from datasets import load_dataset
        nq = load_dataset("google-research-datasets/nq_open", split="validation")
        q2a = {row["question"].strip().lower(): row["answer"] for row in nq}
        for r in records:
            q = sb_index[r["question_id"]]["turns"][0].strip().lower()
            ans = q2a.get(q)
            if ans:
                qid_to_answers[r["question_id"]] = ans

    correct = 0
    skipped = 0
    n_scored = 0
    for r in records:
        answers = qid_to_answers.get(r["question_id"])
        if answers is None:
            skipped += 1
            continue
        pred = r["answer"].strip().split("\n")[0].strip()
        np = normalize_qa(pred)
        ok = any(normalize_qa(a) == np for a in answers)
        if not ok:
            ok = any(normalize_qa(a) and normalize_qa(a) in np for a in answers)
        if ok:
            correct += 1
        n_scored += 1
    score = correct / n_scored * 100 if n_scored else 0.0
    return {"metric": "EM", "score": score, "n": n_scored,
            "correct": correct, "skipped": skipped,
            "source": "specbench_qa_nq_answers.json" if _NQ_LOOKUP_FILE.exists()
                      else "nq_open"}


def score_qa_judge(records, sb_index, judge_url, judge_model, judge_key):
    """Score qa via LLM-judge: ask judge model to label CORRECT/INCORRECT."""
    client, _ = _build_judge_client(judge_url, judge_key)
    correct = 0
    failed = 0
    for r in records:
        q = sb_index[r["question_id"]]["turns"][0].strip()
        prompt = QA_JUDGE_PROMPT.format(question=q, answer=r["answer"].strip())
        try:
            resp = client.chat.completions.create(
                model=judge_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=8,
            )
            text = (resp.choices[0].message.content or "").strip().upper()
            if text.startswith("CORRECT"):
                correct += 1
            elif "CORRECT" in text and "INCORRECT" not in text:
                correct += 1
        except Exception as e:
            print(f"  qa judge error qid={r['question_id']}: {e}")
            failed += 1
    n = len(records) - failed
    score = correct / n * 100 if n else 0.0
    return {"metric": "judge-EM", "score": score, "n": n,
            "correct": correct, "failed": failed, "judge_model": judge_model}


def score_qa(records, sb_index, *, judge=False, judge_url=None,
             judge_model=None, judge_key=None):
    """Dispatch qa scoring: LLM-judge if --qa-judge, else nq_open EM."""
    if judge:
        return score_qa_judge(records, sb_index, judge_url, judge_model, judge_key)
    return score_qa_em(records, sb_index)


def score_rag(records, sb_index):
    """Spec-Bench rag references are a list of acceptable answer fragments per
    question. Score = recall of reference fragments (substring match, case-
    and whitespace-insensitive) averaged across questions."""
    def norm(s):
        return re.sub(r"\s+", " ", s.lower().strip())

    total_recall = 0.0
    n = 0
    for r in records:
        ref = sb_index[r["question_id"]]["reference"][0]
        # ref is list[str] of acceptable fragments; sometimes nested list
        if isinstance(ref, list) and ref and isinstance(ref[0], list):
            ref = ref[0]
        if not isinstance(ref, list):
            ref = [ref]
        ans_norm = norm(r["answer"])
        if not ref:
            continue
        hits = sum(1 for frag in ref if norm(frag) and norm(frag) in ans_norm)
        total_recall += hits / len(ref)
        n += 1
    score = total_recall / n * 100 if n else 0.0
    return {"metric": "Recall", "score": score, "n": n}


def score_mt_bench(records, sb_index, judge_url=None,
                   judge_model="gpt-4o-mini", judge_key=None):
    if not (judge_key or os.environ.get("OPENAI_API_KEY") or judge_url):
        return {"metric": "judge[1-10]", "score": None, "n": len(records),
                "note": "no judge configured; pass --judge-url or set OPENAI_API_KEY"}
    client, _ = _build_judge_client(judge_url, judge_key)
    ratings = []
    for r in records:
        question = sb_index[r["question_id"]]["turns"][0]
        prompt = JUDGE_PROMPT.format(question=question, answer=r["answer"])
        try:
            resp = client.chat.completions.create(
                model=judge_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=512,
            )
            text = resp.choices[0].message.content
            m = re.search(r"\[\[(\d+(?:\.\d+)?)\]\]", text)
            if m:
                ratings.append(float(m.group(1)))
        except Exception as e:
            print(f"  judge error qid={r['question_id']}: {e}")
    if not ratings:
        return {"metric": "judge[1-10]", "score": None, "n": len(records),
                "note": "no successful ratings"}
    mean = sum(ratings) / len(ratings)
    return {"metric": "judge[1-10]", "score": mean, "n": len(records),
            "n_judged": len(ratings), "judge_model": judge_model}


# ---------- driver ----------

CATEGORY_SCORERS = {
    "translation": score_translation,
    "summarization": score_summarization,
    "math_reasoning": score_math_reasoning,
    "qa": score_qa,
    "rag": score_rag,
}


def score_one_file(path, sb_index, args):
    print(f"\n=== {path} ===")
    records = load_answers(path)
    by_cat = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)

    results = {}

    for cat, scorer in CATEGORY_SCORERS.items():
        if cat not in by_cat:
            continue
        if cat == "qa":
            results[cat] = score_qa(
                by_cat[cat], sb_index,
                judge=args.qa_judge,
                judge_url=args.judge_url,
                judge_model=args.judge_model,
                judge_key=args.judge_key,
            )
        else:
            results[cat] = scorer(by_cat[cat], sb_index)

    # MT-Bench: aggregate all 8 mt-bench categories
    mt_records = []
    for cat in MT_BENCH_CATEGORIES:
        mt_records.extend(by_cat.get(cat, []))
    if mt_records:
        if args.mt_judge:
            results["mt_bench"] = score_mt_bench(
                mt_records, sb_index,
                judge_url=args.judge_url,
                judge_model=args.judge_model,
                judge_key=args.judge_key,
            )
        else:
            results["mt_bench"] = {
                "metric": "judge[1-10]", "score": None,
                "n": len(mt_records), "note": "pass --mt-judge to enable"
            }

    # Pretty-print
    order = ["translation", "summarization", "qa", "math_reasoning",
             "rag", "mt_bench"]
    print(f"  {'subtask':<16} {'metric':<14} {'score':>8}  n")
    for k in order:
        if k not in results:
            continue
        r = results[k]
        s = r["score"]
        s_str = f"{s:6.2f}" if isinstance(s, (int, float)) else "  --  "
        print(f"  {k:<16} {r['metric']:<14} {s_str:>8}  {r['n']}")
    return results


def _per_record_correct(answer_records, sb_index, category):
    """Return dict {question_id: bool} of metric-based correctness for the
    records in this category, where definable. Used to compute judge-vs-metric
    agreement. Returns None if not applicable."""
    if category == "math_reasoning":
        out = {}
        for r in answer_records:
            ref_text = sb_index[r["question_id"]]["reference"][0]
            m = re.search(r"####\s*(.+)", ref_text)
            gt = m.group(1).strip().replace(",", "") if m else ref_text.strip()
            ans = r["answer"]
            hash_m = re.findall(r"(?:^|\n)####\s*(-?[\d,]+\.?\d*)", ans)
            if hash_m:
                pred = hash_m[-1].replace(",", "").strip()
            else:
                boxed = re.findall(r"boxed\{([^}]+)\}", ans)
                if boxed:
                    pred = boxed[-1].replace(",", "").strip()
                else:
                    nums = re.findall(r"-?[\d,]+\.?\d*", ans)
                    pred = nums[-1].replace(",", "") if nums else ans.strip()
            out[r["question_id"]] = (pred == gt)
        return out
    if category == "qa":
        qid_to_answers = _load_qa_lookup(sb_index)
        out = {}
        for r in answer_records:
            answers = qid_to_answers.get(r["question_id"])
            if answers is None:
                continue
            pred = r["answer"].strip().split("\n")[0].strip()
            np = normalize_qa(pred)
            ok = any(normalize_qa(a) == np for a in answers)
            if not ok:
                ok = any(normalize_qa(a) and normalize_qa(a) in np for a in answers)
            out[r["question_id"]] = ok
        return out
    return None


def _attach_judgments(all_results, ans_path, jud_path, sb_index):
    print(f"\n=== Judgments: {jud_path} (for {ans_path}) ===")
    with open(jud_path) as f:
        verdicts = [json.loads(l) for l in f]
    answer_records = load_answers(ans_path)
    by_qid_ans = {r["question_id"]: r for r in answer_records}

    by_cat_v = defaultdict(list)
    for v in verdicts:
        by_cat_v[v["category"]].append(v)

    cats_order = ["translation", "summarization", "qa", "math_reasoning",
                  "rag", "writing", "roleplay", "reasoning", "math",
                  "coding", "extraction", "stem", "humanities"]

    print(f"  {'category':<16} {'judge%':>7}  {'n':>4}  "
          f"{'metric%':>8}  {'agree%':>7}")
    judge_results = {}
    for cat in cats_order:
        if cat not in by_cat_v:
            continue
        vs = by_cat_v[cat]
        n_total = len(vs)
        n_correct = sum(1 for v in vs if v["verdict"] == "CORRECT")
        n_unparsed = sum(1 for v in vs
                         if v["verdict"] not in ("CORRECT", "INCORRECT"))
        score = (n_correct / max(n_total - n_unparsed, 1)) * 100
        judge_results[cat] = {
            "judge_score": score,
            "n_total": n_total,
            "n_correct": n_correct,
            "n_unparsed": n_unparsed,
        }

        # Cross-check vs metric-based per-record correctness if we have it
        ans_records_cat = [by_qid_ans[v["question_id"]] for v in vs
                           if v["question_id"] in by_qid_ans]
        metric_map = _per_record_correct(ans_records_cat, sb_index, cat)
        metric_str, agree_str = "  --  ", "  --  "
        if metric_map:
            inter = [v for v in vs if v["question_id"] in metric_map
                     and v["verdict"] in ("CORRECT", "INCORRECT")]
            if inter:
                metric_pct = sum(metric_map[v["question_id"]] for v in inter) / len(inter) * 100
                agree_pct = sum(
                    (v["verdict"] == "CORRECT") == metric_map[v["question_id"]]
                    for v in inter
                ) / len(inter) * 100
                metric_str = f"{metric_pct:7.2f}"
                agree_str = f"{agree_pct:6.2f}"
                judge_results[cat]["metric_pct"] = metric_pct
                judge_results[cat]["agreement_pct"] = agree_pct
                judge_results[cat]["n_intersected"] = len(inter)

        print(f"  {cat:<16} {score:6.2f}  {n_total:>4}  "
              f"{metric_str:>8}  {agree_str:>7}")

    # Stash on the run results dict
    all_results.setdefault(ans_path, {})["__judgments__"] = {
        "path": str(jud_path),
        "by_category": judge_results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--answers", action="append", required=True,
                   help="Path to answers JSONL (repeatable to compare runs)")
    p.add_argument("--mt-judge", action="store_true",
                   help="Use LLM judge for mt-bench categories (1-10)")
    p.add_argument("--qa-judge", action="store_true",
                   help="Use LLM judge for qa (CORRECT/INCORRECT) "
                        "instead of nq_open lookup. Recommended — "
                        "covers all 80 qa prompts.")
    p.add_argument("--judge-url", default=None,
                   help="OpenAI-compatible base URL for the judge model "
                        "(e.g. http://localhost:8001/v1 to use SGLang). "
                        "Defaults to OpenAI public API.")
    p.add_argument("--judge-model", default="gpt-4o-mini",
                   help="Model name for the judge (must match what the "
                        "endpoint serves, e.g. 'Qwen/Qwen3-14B').")
    p.add_argument("--judge-key", default=None,
                   help="API key. Defaults to OPENAI_API_KEY env var. "
                        "For local SGLang, any non-empty string works.")
    p.add_argument("--judgments", action="append", default=[],
                   help="Path to a verdict JSONL produced by "
                        "judge_specbench.py. Repeatable; matched to "
                        "--answers by order.")
    p.add_argument("--output", default=None,
                   help="Write all results to this JSON file")
    args = p.parse_args()

    sb_index = load_specbench_index()
    all_results = {}
    for path in args.answers:
        all_results[path] = score_one_file(path, sb_index, args)

    # Optional: load LLM-judge verdicts and report judge-based accuracy +
    # agreement with metric-based correctness for the records we can score.
    if args.judgments:
        if len(args.judgments) != len(args.answers):
            print("\n[warn] --judgments count differs from --answers count; "
                  "matching by order, extras ignored.")
        for ans_path, jud_path in zip(args.answers, args.judgments):
            if jud_path:
                _attach_judgments(all_results, ans_path, jud_path, sb_index)

    # Side-by-side summary if multiple files
    if len(args.answers) > 1:
        print("\n=== Side-by-side ===")
        order = ["translation", "summarization", "qa", "math_reasoning",
                 "rag", "mt_bench"]
        header = f"{'subtask':<16} {'metric':<14}  " + "  ".join(
            f"{Path(p).stem:>14}" for p in args.answers
        )
        print(header)
        for k in order:
            metrics = [all_results[p].get(k) for p in args.answers]
            present = next((m for m in metrics if m), None)
            if present is None:
                continue
            row = f"{k:<16} {present['metric']:<14}  "
            for m in metrics:
                if m and isinstance(m["score"], (int, float)):
                    row += f"{m['score']:14.2f}  "
                else:
                    row += f"{'--':>14}  "
            print(row)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\nSaved -> {args.output}")
