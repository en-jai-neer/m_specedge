"""
Evaluate SpecEdge accuracy on benchmarks:
  1. MMLU-Pro (knowledge/reasoning, 10-choice)
  2. MATH-500 (math reasoning)
  3. GSM8K (grade school math)
  4. PiQA (physical intuition, 2-choice)
  5. WinoGrande (commonsense, 2-choice)
  6. GPQA-Diamond (graduate-level QA, 4-choice)
  7. HumanEval (code generation)
  8. IFEval (instruction following)

Usage:
  python3 script/eval_benchmarks.py --model Qwen/Qwen3-1.7B --benchmark all
  python3 script/eval_benchmarks.py --model Qwen/Qwen3-14B --benchmark mmlu_pro
  python3 script/eval_benchmarks.py --model Qwen/Qwen3-1.7B --benchmark gsm8k
"""

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(model_name, device="cuda:0"):
    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map=device
    )
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt, max_new_tokens=512, device="cuda:0"):
    # Apply chat template for Qwen3 models
    # Append /no_think to disable thinking mode
    messages = [{"role": "user", "content": prompt + " /no_think"}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False
        )
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

    # Strip thinking tags if present
    if "</think>" in response:
        response = response.split("</think>")[-1].strip()

    return response


# ============================================================
# Benchmark 1: MMLU-Pro
# ============================================================
def eval_mmlu_pro(model, tokenizer, n_samples=200):
    """MMLU-Pro: 10-choice multiple choice."""
    from datasets import load_dataset

    print("\n=== MMLU-Pro ===")
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")

    correct = 0
    total = 0
    choices = "ABCDEFGHIJ"
    per_question = []

    for i, item in enumerate(ds):
        if i >= n_samples:
            break

        question = item["question"]
        options = item["options"]
        answer = item["answer"]

        # Build prompt
        option_text = "\n".join(f"{choices[j]}. {opt}" for j, opt in enumerate(options))
        prompt = (
            f"Answer the following multiple choice question. "
            f"Reply with ONLY the letter of the correct answer.\n\n"
            f"Question: {question}\n{option_text}\n\nAnswer:"
        )

        response = generate(model, tokenizer, prompt, max_new_tokens=512)
        # Extract answer letter from response
        resp = response.strip().upper()
        pred = None
        # Try patterns in order: most specific first
        for pattern in [
            r'ANSWER IS\s*\(?([A-J])\)?',  # "answer is X" or "answer is (X)"
            r'ANSWER:\s*\(?([A-J])\)?',     # "answer: X"
            r'\(([A-J])\)',                  # (X)
            r'^([A-J])[\.\s,]',              # starts with "X." or "X "
            r'^([A-J])$',                    # just the letter
        ]:
            m = re.search(pattern, resp)
            if m:
                pred = m.group(1)
                break
        if pred is None:
            pred = resp[:1] if resp else ""

        is_correct = pred == answer
        if is_correct:
            correct += 1
        total += 1
        per_question.append({"idx": i, "pred": pred, "answer": answer, "correct": is_correct})

        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{n_samples}] Accuracy: {correct/total*100:.1f}%")

    acc = correct / total * 100
    print(f"  MMLU-Pro: {correct}/{total} = {acc:.1f}%")
    return {"benchmark": "MMLU-Pro", "correct": correct, "total": total, "accuracy": acc, "per_question": per_question}


def _extract_boxed(text):
    """Extract content from last \\boxed{...}, handling nested braces."""
    # Find all \boxed{ positions
    positions = [m.start() for m in re.finditer(r'\\?boxed\{', text)]
    if not positions:
        return None
    # Take the last one
    start = positions[-1]
    brace_start = text.index('{', start)
    depth = 0
    for i in range(brace_start, len(text)):
        if text[i] == '{':
            depth += 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0:
                return text[brace_start + 1:i].strip()
    return None


def _normalize_math(s):
    """Normalize math answer for comparison."""
    if s is None:
        return ""
    s = s.strip()
    # Remove spaces, dollar signs
    s = s.replace(" ", "").replace("$", "")
    # Normalize common LaTeX
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\;", "")
    # Try to evaluate simple fractions: \frac{a}{b} -> a/b
    frac_match = re.match(r"^\\frac\{([^}]+)\}\{([^}]+)\}$", s)
    if frac_match:
        try:
            num = float(frac_match.group(1))
            den = float(frac_match.group(2))
            return str(num / den)
        except (ValueError, ZeroDivisionError):
            pass
    # Try numeric comparison
    try:
        return str(float(s))
    except ValueError:
        return s


# ============================================================
# Benchmark 2: MATH-500
# ============================================================
def eval_math500(model, tokenizer, n_samples=200):
    """MATH-500: math reasoning with exact answer match."""
    from datasets import load_dataset

    print("\n=== MATH-500 ===")
    try:
        ds = load_dataset("ricdomolm/MATH-500", split="test")
    except Exception:
        ds = load_dataset("hendrycks/competition_math", split="test")

    correct = 0
    total = 0
    per_question = []

    for i, item in enumerate(ds):
        if i >= n_samples:
            break

        problem = item.get("problem", item.get("question", ""))
        solution = item.get("answer", item.get("solution", ""))

        # Extract ground truth (handle nested braces for \frac etc.)
        ground_truth = _extract_boxed(str(solution)) or str(solution).strip()

        prompt = (
            f"Solve the following math problem. "
            f"Put your final answer in \\boxed{{}}.\n\n"
            f"Problem: {problem}\n\nSolution:"
        )

        response = generate(model, tokenizer, prompt, max_new_tokens=512)

        # Extract answer from response (boxed first, then last number)
        pred = _extract_boxed(response)
        if pred is None:
            numbers = re.findall(r"-?\d+\.?\d*", response)
            pred = numbers[-1] if numbers else response.strip()

        is_correct = _normalize_math(pred) == _normalize_math(ground_truth)
        if is_correct:
            correct += 1
        total += 1
        per_question.append({"idx": i, "pred": pred or "", "answer": ground_truth, "correct": is_correct})

        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{n_samples}] Accuracy: {correct/total*100:.1f}%")

    acc = correct / total * 100
    print(f"  MATH-500: {correct}/{total} = {acc:.1f}%")
    return {"benchmark": "MATH-500", "correct": correct, "total": total, "accuracy": acc, "per_question": per_question}


# ============================================================
# Benchmark 3: GSM8K
# ============================================================
def eval_gsm8k(model, tokenizer, n_samples=200):
    """GSM8K: grade school math with chain-of-thought."""
    from datasets import load_dataset

    print("\n=== GSM8K ===")
    ds = load_dataset("openai/gsm8k", "main", split="test")

    correct = 0
    total = 0
    per_question = []

    for i, item in enumerate(ds):
        if i >= n_samples:
            break

        question = item["question"]
        # Ground truth: last line after "####"
        answer_text = item["answer"]
        gt_match = re.search(r"####\s*(.+)", answer_text)
        ground_truth = gt_match.group(1).strip().replace(",", "") if gt_match else answer_text.strip()

        prompt = (
            f"Solve the following math problem step by step. "
            f"Give your final numeric answer after '####'.\n\n"
            f"Question: {question}\n\nAnswer:"
        )

        response = generate(model, tokenizer, prompt, max_new_tokens=512)

        # Extract answer: #### with number first (most reliable), then boxed, then last number
        hash_matches = re.findall(r"(?:^|\n)####\s*(-?[\d,]+\.?\d*)", response)
        if hash_matches:
            pred = hash_matches[-1].strip().replace(",", "")
        else:
            boxed = re.findall(r"boxed\{([^}]+)\}", response)
            if boxed:
                pred = boxed[-1].strip().replace(",", "")
            else:
                numbers = re.findall(r"-?[\d,]+\.?\d*", response)
                pred = numbers[-1].replace(",", "") if numbers else response.strip()

        is_correct = pred == ground_truth
        if is_correct:
            correct += 1
        total += 1
        per_question.append({"idx": i, "pred": pred, "answer": ground_truth, "correct": is_correct})

        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{n_samples}] Accuracy: {correct/total*100:.1f}%")

    acc = correct / total * 100
    print(f"  GSM8K: {correct}/{total} = {acc:.1f}%")
    return {"benchmark": "GSM8K", "correct": correct, "total": total, "accuracy": acc, "per_question": per_question}


# ============================================================
# Benchmark 4: PiQA
# ============================================================
def eval_piqa(model, tokenizer, n_samples=200):
    """PiQA: physical intuition QA, 2-choice."""
    from datasets import load_dataset

    print("\n=== PiQA ===")
    ds = load_dataset("ybisk/piqa", split="validation", trust_remote_code=True)

    correct = 0
    total = 0
    per_question = []

    for i, item in enumerate(ds):
        if i >= n_samples:
            break

        goal = item["goal"]
        sol1 = item["sol1"]
        sol2 = item["sol2"]
        answer = item["label"]  # 0 or 1

        prompt = (
            f"Which solution is better for the following goal? "
            f"Reply with ONLY 'A' or 'B'.\n\n"
            f"Goal: {goal}\n"
            f"A. {sol1}\n"
            f"B. {sol2}\n\n"
            f"Answer:"
        )

        response = generate(model, tokenizer, prompt, max_new_tokens=32)
        resp = response.strip().upper()

        pred = None
        for pattern in [r'([AB])[\.\s,]', r'^([AB])$']:
            m = re.search(pattern, resp)
            if m:
                pred = m.group(1)
                break
        if pred is None:
            pred = resp[:1] if resp else ""

        pred_idx = 0 if pred == "A" else 1
        is_correct = pred_idx == answer
        if is_correct:
            correct += 1
        total += 1
        per_question.append({"idx": i, "pred": pred, "answer": "A" if answer == 0 else "B", "correct": is_correct})

        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{n_samples}] Accuracy: {correct/total*100:.1f}%")

    acc = correct / total * 100
    print(f"  PiQA: {correct}/{total} = {acc:.1f}%")
    return {"benchmark": "PiQA", "correct": correct, "total": total, "accuracy": acc, "per_question": per_question}


# ============================================================
# Benchmark 5: WinoGrande
# ============================================================
def eval_winogrande(model, tokenizer, n_samples=200):
    """WinoGrande: commonsense reasoning, 2-choice."""
    from datasets import load_dataset

    print("\n=== WinoGrande ===")
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation", trust_remote_code=True)

    correct = 0
    total = 0
    per_question = []

    for i, item in enumerate(ds):
        if i >= n_samples:
            break

        sentence = item["sentence"]
        option1 = item["option1"]
        option2 = item["option2"]
        answer = item["answer"]  # "1" or "2"

        prompt = (
            f"Fill in the blank with the correct option. "
            f"Reply with ONLY 'A' or 'B'.\n\n"
            f"Sentence: {sentence}\n"
            f"A. {option1}\n"
            f"B. {option2}\n\n"
            f"Answer:"
        )

        response = generate(model, tokenizer, prompt, max_new_tokens=32)
        resp = response.strip().upper()

        pred = None
        for pattern in [r'([AB])[\.\s,]', r'^([AB])$']:
            m = re.search(pattern, resp)
            if m:
                pred = m.group(1)
                break
        if pred is None:
            pred = resp[:1] if resp else ""

        pred_ans = "1" if pred == "A" else "2"
        is_correct = pred_ans == answer
        if is_correct:
            correct += 1
        total += 1
        per_question.append({"idx": i, "pred": pred, "answer": "A" if answer == "1" else "B", "correct": is_correct})

        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{n_samples}] Accuracy: {correct/total*100:.1f}%")

    acc = correct / total * 100
    print(f"  WinoGrande: {correct}/{total} = {acc:.1f}%")
    return {"benchmark": "WinoGrande", "correct": correct, "total": total, "accuracy": acc, "per_question": per_question}


# ============================================================
# Benchmark 6: GPQA-Diamond
# ============================================================
def eval_gpqa_diamond(model, tokenizer, n_samples=200):
    """GPQA-Diamond: graduate-level QA, 4-choice."""
    from datasets import load_dataset

    print("\n=== GPQA-Diamond ===")
    ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train", trust_remote_code=True)

    correct = 0
    total = 0
    choices = "ABCD"
    per_question = []

    for i, item in enumerate(ds):
        if i >= n_samples:
            break

        question = item["Question"]
        options = [
            item["Correct Answer"],
            item["Incorrect Answer 1"],
            item["Incorrect Answer 2"],
            item["Incorrect Answer 3"],
        ]
        # The correct answer is always the first one in the raw data;
        # shuffle deterministically based on index
        import hashlib
        seed = int(hashlib.md5(f"{i}".encode()).hexdigest(), 16) % (2**32)
        rng = __import__("random").Random(seed)
        order = list(range(4))
        rng.shuffle(order)
        shuffled_options = [options[j] for j in order]
        correct_idx = order.index(0)  # where "Correct Answer" ended up

        option_text = "\n".join(f"{choices[j]}. {opt}" for j, opt in enumerate(shuffled_options))
        prompt = (
            f"Answer the following multiple choice question. "
            f"Reply with ONLY the letter of the correct answer.\n\n"
            f"Question: {question}\n{option_text}\n\nAnswer:"
        )

        response = generate(model, tokenizer, prompt, max_new_tokens=512)
        resp = response.strip().upper()

        pred = None
        for pattern in [
            r'ANSWER IS\s*\(?([A-D])\)?',
            r'ANSWER:\s*\(?([A-D])\)?',
            r'\(([A-D])\)',
            r'^([A-D])[\.\s,]',
            r'^([A-D])$',
        ]:
            m = re.search(pattern, resp)
            if m:
                pred = m.group(1)
                break
        if pred is None:
            pred = resp[:1] if resp else ""

        answer_letter = choices[correct_idx]
        is_correct = pred == answer_letter
        if is_correct:
            correct += 1
        total += 1
        per_question.append({"idx": i, "pred": pred, "answer": answer_letter, "correct": is_correct})

        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{n_samples}] Accuracy: {correct/total*100:.1f}%")

    acc = correct / total * 100
    print(f"  GPQA-Diamond: {correct}/{total} = {acc:.1f}%")
    return {"benchmark": "GPQA-Diamond", "correct": correct, "total": total, "accuracy": acc, "per_question": per_question}


# ============================================================
# Benchmark 7: HumanEval
# ============================================================
def eval_humaneval(model, tokenizer, n_samples=100):
    """HumanEval: code generation with test case verification."""
    from datasets import load_dataset

    print("\n=== HumanEval ===")
    ds = load_dataset("openai/openai_humaneval", split="test")

    correct = 0
    total = 0

    for i, item in enumerate(ds):
        if i >= n_samples:
            break

        prompt_code = item["prompt"]
        test_code = item["test"]
        entry_point = item["entry_point"]

        prompt = (
            f"Complete the following Python function. "
            f"Return ONLY the function body, no explanation.\n\n"
            f"{prompt_code}"
        )

        response = generate(model, tokenizer, prompt, max_new_tokens=256)

        # Try to execute
        full_code = prompt_code + response + "\n" + test_code
        # Add check call
        full_code += f"\ncheck({entry_point})"

        try:
            exec(full_code, {})
            correct += 1
        except Exception:
            pass
        total += 1

        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{n_samples}] Pass rate: {correct/total*100:.1f}%")

    acc = correct / total * 100
    print(f"  HumanEval: {correct}/{total} = {acc:.1f}%")
    return {"benchmark": "HumanEval", "correct": correct, "total": total, "accuracy": acc}


# ============================================================
# Benchmark 4: IFEval
# ============================================================
def eval_ifeval(model, tokenizer, n_samples=200):
    """IFEval: instruction following with verifiable constraints."""
    from datasets import load_dataset

    print("\n=== IFEval ===")
    ds = load_dataset("google/IFEval", split="train")

    correct = 0
    total = 0

    for i, item in enumerate(ds):
        if i >= n_samples:
            break

        prompt = item["prompt"]
        instruction_ids = item.get("instruction_id_list", [])

        response = generate(model, tokenizer, prompt, max_new_tokens=512)

        # Simple verification of common constraints
        passed = True
        for inst_id in instruction_ids:
            inst = str(inst_id).lower()
            if "lowercase" in inst and response != response.lower():
                passed = False
            elif "uppercase" in inst and response != response.upper():
                passed = False
            elif "word_count" in inst:
                # Check approximate word count constraints
                pass
            elif "bullet" in inst and "•" not in response and "- " not in response and "* " not in response:
                passed = False
            elif "json" in inst:
                try:
                    json.loads(response)
                except (json.JSONDecodeError, ValueError):
                    if "{" not in response:
                        passed = False

        if passed:
            correct += 1
        total += 1

        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{n_samples}] Accuracy: {correct/total*100:.1f}%")

    acc = correct / total * 100
    print(f"  IFEval: {correct}/{total} = {acc:.1f}%")
    return {"benchmark": "IFEval", "correct": correct, "total": total, "accuracy": acc}


# ============================================================
# Spec-Bench aligned evaluators
# ------------------------------------------------------------
# These read the prompts from data/specbench_prompts.jsonl (the official
# spec_bench/question.jsonl from hemingkx/Spec-Bench) and score them on the
# *exact* 80 examples that Spec-Bench uses for each subtask. Reference
# answers are embedded in the file for translation/summarization/
# math_reasoning/rag (and most mt-bench categories). For qa (Natural
# Questions) the references aren't embedded, so we pull them from the
# nq_open HF dataset by exact question match.
# ============================================================

SPECBENCH_FILE = Path("data/specbench_prompts.jsonl")


def _load_specbench(category):
    """Yield records from data/specbench_prompts.jsonl filtered by category."""
    with open(SPECBENCH_FILE) as f:
        for line in f:
            d = json.loads(line)
            if d.get("category") == category:
                yield d


def _strip_translate_prefix(text):
    """Spec-Bench translation prompts begin with 'Translate German to English: '."""
    prefix = "Translate German to English: "
    return text[len(prefix):] if text.startswith(prefix) else text


def _strip_summarize_prefix(text):
    """Spec-Bench summarization prompts begin with 'Summarize: '."""
    prefix = "Summarize: "
    return text[len(prefix):] if text.startswith(prefix) else text


# ============================================================
# Benchmark 9: CNN/DailyMail (Spec-Bench summarization, ROUGE)
# ============================================================
def eval_cnn_dailymail(model, tokenizer, n_samples=80):
    """Spec-Bench summarization (80 CNN/DailyMail articles), scored with ROUGE."""
    from rouge_score import rouge_scorer

    print("\n=== CNN/DailyMail (Spec-Bench summarization) ===")
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    items = list(_load_specbench("summarization"))[:n_samples]
    r1 = r2 = rl = 0.0
    total = 0
    per_question = []

    for i, item in enumerate(items):
        article = _strip_summarize_prefix(item["turns"][0])
        reference = item["reference"][0]

        prompt = (
            f"Summarize the following article in 2-3 sentences.\n\n"
            f"Article: {article}\n\nSummary:"
        )
        response = generate(model, tokenizer, prompt, max_new_tokens=200)
        scores = scorer.score(reference, response)
        r1 += scores["rouge1"].fmeasure
        r2 += scores["rouge2"].fmeasure
        rl += scores["rougeL"].fmeasure
        total += 1
        per_question.append({
            "question_id": item["question_id"],
            "rouge1": scores["rouge1"].fmeasure,
            "rouge2": scores["rouge2"].fmeasure,
            "rougeL": scores["rougeL"].fmeasure,
        })

        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(items)}] ROUGE-L: {rl/total*100:.2f}")

    r1, r2, rl = r1 / total * 100, r2 / total * 100, rl / total * 100
    print(f"  CNN/DM: ROUGE-1={r1:.2f}  ROUGE-2={r2:.2f}  ROUGE-L={rl:.2f}")
    return {
        "benchmark": "CNN/DM",
        "metric": "ROUGE-L",
        "accuracy": rl,
        "rouge1": r1,
        "rouge2": r2,
        "rougeL": rl,
        "correct": round(rl),
        "total": total,
        "per_question": per_question,
    }


# ============================================================
# Benchmark 10: Natural Questions (Exact Match)
# ============================================================
def _normalize_qa(s):
    """SQuAD/NQ-style answer normalization."""
    import string
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def eval_nq_open(model, tokenizer, n_samples=80):
    """Spec-Bench QA (80 Natural Questions), exact-match against NQ-Open answers.

    The Spec-Bench file does not embed references for qa, so we look up answers
    in the nq_open HF dataset by exact question-string match.
    """
    from datasets import load_dataset

    print("\n=== Natural Questions (Spec-Bench qa) ===")
    items = list(_load_specbench("qa"))[:n_samples]

    print("  Loading nq_open to resolve answers...")
    nq = load_dataset("google-research-datasets/nq_open", split="validation")
    q2a = {row["question"].strip().lower(): row["answer"] for row in nq}

    correct = 0
    total = 0
    missing = 0
    per_question = []

    for i, item in enumerate(items):
        question = item["turns"][0].strip()
        answers = q2a.get(question.lower())
        if answers is None:
            # Some Spec-Bench qa prompts may be lightly reformatted;
            # try a normalized lookup.
            norm_key = re.sub(r"\s+", " ", question.lower().strip().rstrip("?"))
            for k, v in q2a.items():
                if re.sub(r"\s+", " ", k.strip().rstrip("?")) == norm_key:
                    answers = v
                    break
        if answers is None:
            missing += 1
            per_question.append({"question_id": item["question_id"],
                                 "question": question, "answers": None,
                                 "pred": None, "correct": False,
                                 "skipped": True})
            continue

        prompt = (
            f"Answer the following question as briefly as possible "
            f"(a few words).\n\nQuestion: {question}\nAnswer:"
        )
        response = generate(model, tokenizer, prompt, max_new_tokens=64)
        pred = response.strip().split("\n")[0].strip()

        norm_pred = _normalize_qa(pred)
        is_correct = any(_normalize_qa(a) == norm_pred for a in answers)
        if not is_correct:
            is_correct = any(
                _normalize_qa(a) and _normalize_qa(a) in norm_pred for a in answers
            )

        if is_correct:
            correct += 1
        total += 1
        per_question.append({
            "question_id": item["question_id"],
            "pred": pred,
            "answers": answers,
            "correct": is_correct,
        })

        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(items)}] EM: {correct/max(total,1)*100:.1f}%  (missing={missing})")

    acc = correct / total * 100 if total else 0.0
    print(f"  NQ-Open: {correct}/{total} = {acc:.1f}% (EM)  [skipped {missing} unmatched]")
    return {
        "benchmark": "NQ-Open",
        "metric": "EM",
        "correct": correct,
        "total": total,
        "skipped": missing,
        "accuracy": acc,
        "per_question": per_question,
    }


# ============================================================
# Benchmark 11: WMT14 de-en (BLEU)
# ============================================================
def eval_wmt14_de_en(model, tokenizer, n_samples=80):
    """Spec-Bench translation (80 WMT14 de->en), scored with sacreBLEU."""
    import sacrebleu

    print("\n=== WMT14 de-en (Spec-Bench translation) ===")
    items = list(_load_specbench("translation"))[:n_samples]

    predictions = []
    references = []
    per_question = []

    for i, item in enumerate(items):
        de = _strip_translate_prefix(item["turns"][0])
        en = item["reference"][0]

        prompt = (
            f"Translate the following German text to English. "
            f"Reply with only the translation.\n\n"
            f"German: {de}\nEnglish:"
        )
        response = generate(model, tokenizer, prompt, max_new_tokens=256)
        pred = response.strip().split("\n")[0].strip()
        predictions.append(pred)
        references.append(en)
        per_question.append({
            "question_id": item["question_id"],
            "pred": pred,
            "reference": en,
        })

        if (i + 1) % 20 == 0:
            interim = sacrebleu.corpus_bleu(predictions, [references]).score
            print(f"  [{i+1}/{len(items)}] BLEU: {interim:.2f}")

    bleu = sacrebleu.corpus_bleu(predictions, [references]).score
    total = len(predictions)
    print(f"  WMT14 de-en: BLEU = {bleu:.2f} (n={total})")
    return {
        "benchmark": "WMT14-deen",
        "metric": "BLEU",
        "accuracy": bleu,
        "correct": round(bleu),
        "total": total,
        "per_question": per_question,
    }


# ============================================================
# Benchmark 12: MT-Bench (LLM-as-judge)
# ============================================================
_MT_JUDGE_PROMPT = (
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

_MT_BENCH_CATEGORIES = {
    "writing", "roleplay", "reasoning", "math", "coding",
    "extraction", "stem", "humanities",
}


def _judge_with_openai(question, answer, judge_model="gpt-4o-mini"):
    """Returns float rating in [1,10] or None on failure."""
    try:
        from openai import OpenAI
    except ImportError:
        return None
    client = OpenAI()
    try:
        resp = client.chat.completions.create(
            model=judge_model,
            messages=[{"role": "user", "content": _MT_JUDGE_PROMPT.format(
                question=question, answer=answer)}],
            temperature=0.0,
            max_tokens=512,
        )
        text = resp.choices[0].message.content
        m = re.search(r"\[\[(\d+(?:\.\d+)?)\]\]", text)
        if m:
            return float(m.group(1))
    except Exception as e:
        print(f"    judge error: {e}")
    return None


def eval_mt_bench(model, tokenizer, n_samples=80):
    """Spec-Bench MT-Bench (80 prompts across writing/roleplay/reasoning/math/
    coding/extraction/stem/humanities). Judged 1-10 by GPT-4 if OPENAI_API_KEY
    is set; otherwise generates answers only."""
    import os

    print("\n=== MT-Bench (Spec-Bench) ===")
    judge_model = os.environ.get("MT_BENCH_JUDGE", "gpt-4o-mini")
    have_key = bool(os.environ.get("OPENAI_API_KEY"))
    if not have_key:
        print("  OPENAI_API_KEY not set — generating answers only (no scoring).")

    questions = []
    for cat in _MT_BENCH_CATEGORIES:
        questions.extend(_load_specbench(cat))
    questions = questions[:n_samples]
    ratings = []
    per_question = []

    for i, item in enumerate(questions):
        question = item["turns"][0]
        category = item["category"]
        answer = generate(model, tokenizer, question, max_new_tokens=1024)

        rating = None
        if have_key:
            rating = _judge_with_openai(question, answer, judge_model)
            if rating is not None:
                ratings.append(rating)

        per_question.append({
            "idx": i,
            "question_id": item.get("question_id"),
            "category": category,
            "answer": answer,
            "rating": rating,
        })

        if (i + 1) % 10 == 0:
            if ratings:
                print(f"  [{i+1}/{len(questions)}] mean rating: {sum(ratings)/len(ratings):.2f}")
            else:
                print(f"  [{i+1}/{len(questions)}] generated")

    total = len(questions)
    if ratings:
        mean_rating = sum(ratings) / len(ratings)
        # Convert 1-10 -> 0-100 for the unified summary table
        acc = mean_rating * 10
        print(f"  MT-Bench: mean rating = {mean_rating:.2f} / 10  (judge={judge_model})")
    else:
        mean_rating = 0.0
        acc = 0.0
        print(f"  MT-Bench: {total} answers generated (no judge)")

    return {
        "benchmark": "MT-Bench",
        "metric": "judge[1-10]",
        "accuracy": acc,
        "mean_rating": mean_rating,
        "n_judged": len(ratings),
        "correct": round(mean_rating * 10) if ratings else 0,
        "total": total,
        "per_question": per_question,
    }


# ============================================================
# Benchmark 13: GSM8K (Spec-Bench math_reasoning subset)
# ============================================================
def eval_gsm8k_specbench(model, tokenizer, n_samples=80):
    """Spec-Bench math_reasoning (80 GSM8K problems), exact-match on numeric answer."""
    print("\n=== GSM8K (Spec-Bench math_reasoning) ===")
    items = list(_load_specbench("math_reasoning"))[:n_samples]

    correct = 0
    total = 0
    per_question = []

    for i, item in enumerate(items):
        question = item["turns"][0]
        # GSM8K reference text ends with "#### N"
        ref_text = item["reference"][0]
        gt_match = re.search(r"####\s*(.+)", ref_text)
        ground_truth = (
            gt_match.group(1).strip().replace(",", "") if gt_match else ref_text.strip()
        )

        prompt = (
            f"Solve the following math problem step by step. "
            f"Give your final numeric answer after '####'.\n\n"
            f"Question: {question}\n\nAnswer:"
        )
        response = generate(model, tokenizer, prompt, max_new_tokens=512)

        hash_matches = re.findall(r"(?:^|\n)####\s*(-?[\d,]+\.?\d*)", response)
        if hash_matches:
            pred = hash_matches[-1].strip().replace(",", "")
        else:
            boxed = re.findall(r"boxed\{([^}]+)\}", response)
            if boxed:
                pred = boxed[-1].strip().replace(",", "")
            else:
                numbers = re.findall(r"-?[\d,]+\.?\d*", response)
                pred = numbers[-1].replace(",", "") if numbers else response.strip()

        is_correct = pred == ground_truth
        if is_correct:
            correct += 1
        total += 1
        per_question.append({
            "question_id": item["question_id"],
            "pred": pred,
            "answer": ground_truth,
            "correct": is_correct,
        })

        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(items)}] EM: {correct/total*100:.1f}%")

    acc = correct / total * 100
    print(f"  GSM8K (Spec-Bench): {correct}/{total} = {acc:.1f}%")
    return {
        "benchmark": "GSM8K-SB",
        "metric": "EM",
        "correct": correct,
        "total": total,
        "accuracy": acc,
        "per_question": per_question,
    }


# ============================================================
# Benchmark 14: RAG (Spec-Bench, ROUGE against reference)
# ============================================================
def eval_rag(model, tokenizer, n_samples=80):
    """Spec-Bench RAG (80 retrieval-augmented QA), scored with ROUGE-L vs reference."""
    from rouge_score import rouge_scorer

    print("\n=== RAG (Spec-Bench) ===")
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    items = list(_load_specbench("rag"))[:n_samples]

    r1 = rl = 0.0
    total = 0
    per_question = []

    for i, item in enumerate(items):
        prompt_text = item["turns"][0]
        reference = item["reference"][0]

        response = generate(model, tokenizer, prompt_text, max_new_tokens=256)
        scores = scorer.score(reference, response)
        r1 += scores["rouge1"].fmeasure
        rl += scores["rougeL"].fmeasure
        total += 1
        per_question.append({
            "question_id": item["question_id"],
            "rouge1": scores["rouge1"].fmeasure,
            "rougeL": scores["rougeL"].fmeasure,
        })

        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(items)}] ROUGE-L: {rl/total*100:.2f}")

    r1, rl = r1 / total * 100, rl / total * 100
    print(f"  RAG: ROUGE-1={r1:.2f}  ROUGE-L={rl:.2f}")
    return {
        "benchmark": "RAG",
        "metric": "ROUGE-L",
        "accuracy": rl,
        "rouge1": r1,
        "rougeL": rl,
        "correct": round(rl),
        "total": total,
        "per_question": per_question,
    }


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Model name or path")
    parser.add_argument("--benchmark", default="all",
                        choices=["all", "mmlu_pro", "math500", "gsm8k", "piqa",
                                 "winogrande", "gpqa_diamond", "humaneval", "ifeval",
                                 "cnn_dailymail", "nq_open", "wmt14_de_en", "mt_bench",
                                 "gsm8k_specbench", "rag", "specbench_components"])
    parser.add_argument("--n_samples", type=int, default=200, help="Samples per benchmark")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default=None, help="Output JSON path")
    args = parser.parse_args()

    model, tokenizer = load_model(args.model, args.device)

    results = []

    benchmarks = {
        "mmlu_pro": eval_mmlu_pro,
        "math500": eval_math500,
        "gsm8k": eval_gsm8k,
        "piqa": eval_piqa,
        "winogrande": eval_winogrande,
        "gpqa_diamond": eval_gpqa_diamond,
        "humaneval": eval_humaneval,
        "ifeval": eval_ifeval,
        "cnn_dailymail": eval_cnn_dailymail,
        "nq_open": eval_nq_open,
        "wmt14_de_en": eval_wmt14_de_en,
        "mt_bench": eval_mt_bench,
        "gsm8k_specbench": eval_gsm8k_specbench,
        "rag": eval_rag,
    }

    # Convenience group: all 6 Spec-Bench subtasks (aligned to the official 80-per-category split).
    SPECBENCH_COMPONENTS = [
        "mt_bench", "wmt14_de_en", "cnn_dailymail",
        "nq_open", "gsm8k_specbench", "rag",
    ]

    def _samples_for(name):
        if name == "humaneval":
            return min(args.n_samples, 100)
        if name in ("mt_bench", "wmt14_de_en", "cnn_dailymail",
                    "nq_open", "gsm8k_specbench", "rag"):
            return min(args.n_samples, 80)
        return args.n_samples

    if args.benchmark == "all":
        for name, fn in benchmarks.items():
            results.append(fn(model, tokenizer, n_samples=_samples_for(name)))
    elif args.benchmark == "specbench_components":
        for name in SPECBENCH_COMPONENTS:
            results.append(benchmarks[name](model, tokenizer, n_samples=_samples_for(name)))
    else:
        fn = benchmarks[args.benchmark]
        results.append(fn(model, tokenizer, n_samples=_samples_for(args.benchmark)))

    # Summary
    print(f"\n{'='*60}")
    print(f"Model: {args.model}")
    print(f"{'='*60}")
    for r in results:
        metric = r.get("metric", "acc%")
        print(f"  {r['benchmark']:>14} [{metric:>10}]: {r['accuracy']:6.2f}  (n={r['total']})")

    # Save
    output_path = args.output or f"result/eval_{args.model.split('/')[-1]}_{args.benchmark}.json"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"model": args.model, "results": results}, f, indent=2)
    print(f"\nSaved to {output_path}")
