import json
import random
import subprocess
import time
from contextlib import contextmanager
from typing import Optional, Union

import numpy as np
import torch
from transformers.models.auto.modeling_auto import AutoModelForCausalLM
from transformers.models.auto.tokenization_auto import AutoTokenizer

from model.llama import LlamaForCausalLM
from model.qwen3 import Qwen3ForCausalLM


def parse_config_version(version: str) -> tuple[str, str]:
    """
    parse '<config-type>/version to (config_type, version)
    """
    config_type, version = version.split("/")
    return config_type, version


def convert_dtype(dtype: str) -> torch.dtype:
    match dtype:
        case "int8":
            return torch.int8
        case "fp8":
            return torch.float8_e4m3fn
        case "bf16":
            return torch.bfloat16
        case "fp16":
            return torch.float16
        case "fp32":
            return torch.float32
        case _:
            raise ValueError(f"Unsupported dtype: {dtype}")


def load_model(name: str, device: torch.device, dtype: torch.dtype):
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=dtype, device_map=device
    )
    model.eval()
    return model




class Int8Linear(torch.nn.Module):
    """INT8 weight-only linear layer using torch._weight_int8pack_mm.

    Stores weights as INT8 with per-channel scales. During forward,
    performs fused dequant + matmul via native PyTorch op (CUDA Graph compatible).
    """

    def __init__(self, linear: torch.nn.Linear):
        super().__init__()
        w = linear.weight.data  # [out_features, in_features]
        scale = w.abs().amax(dim=1) / 127.0  # [out_features]
        scale = scale.clamp(min=1e-8)
        w_int8 = (w / scale.unsqueeze(1)).round().clamp(-128, 127).to(torch.int8)
        self.register_buffer("weight_int8", w_int8)
        self.register_buffer("scale", scale.to(w.dtype))
        self.bias = linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        x_2d = x.view(-1, orig_shape[-1])
        out = torch._weight_int8pack_mm(x_2d, self.weight_int8, self.scale)
        if self.bias is not None:
            out = out + self.bias
        return out.view(*orig_shape[:-1], out.shape[-1]).to(orig_dtype)


def _quantize_int8(model: torch.nn.Module):
    """Replace all nn.Linear layers with Int8Linear (in-place)."""
    for name, child in model.named_children():
        if isinstance(child, torch.nn.Linear):
            setattr(model, name, Int8Linear(child))
        else:
            _quantize_int8(child)


def load_graph_model(
    name: str,
    device: torch.device,
    dtype: torch.dtype,
    quantize: str = "none",
    max_n_beams: int = 64,
):
    # GPTQ path: load pre-quantized model via gptqmodel/transformers
    if quantize == "gptq":
        return _load_gptq_model(name, device)

    # bitsandbytes 4-bit path
    if quantize == "bnb4":
        return _load_bnb4_model(name, device)

    legacy_int8 = dtype == torch.int8 and quantize == "none"
    load_dtype = torch.float16 if (legacy_int8 or quantize != "none") else dtype

    kwargs = {"torch_dtype": load_dtype, "device_map": device}

    if "llama" in name.lower() or "vicuna" in name.lower():
        model = LlamaForCausalLM.from_pretrained(name, **kwargs)
    elif "qwen3" in name.lower():
        model = Qwen3ForCausalLM.from_pretrained(name, **kwargs)
    else:
        raise ValueError(
            f"Unsupported model: {name}. Only Llama and Qwen models are supported."
        )

    if legacy_int8:
        _quantize_int8(model)
    elif quantize.startswith("trt_"):
        from quantize import quantize_model

        method = quantize.removeprefix("trt_")  # "w8a8" or "w8a16"
        n = quantize_model(
            model, method=method, max_batch=max_n_beams, mode="fused_mlp",
        )
        print(f"Replaced {n} MLP blocks with TRT fused {method.upper()}")

    model.eval()
    return model


def _load_gptq_model(name: str, device: torch.device):
    """
    Load a GPTQ pre-quantized model by:
    1. Loading GPTQ model via AutoModelForCausalLM (gets MarlinQuantLinear layers)
    2. Loading specedge custom model from the base model
    3. Swapping nn.Linear layers with MarlinQuantLinear from the GPTQ model
    """
    import logging

    logger = logging.getLogger()

    # Patch gptqmodel linalg warmup (cusolver compat issue on Jetson)
    try:
        import gptqmodel.utils.linalg_warmup as lw
        lw._run_cholesky_and_eigh = lambda *a, **k: None
        lw.run_torch_linalg_warmup = lambda *a, **k: None
    except ImportError:
        pass

    from transformers import AutoModelForCausalLM, AutoConfig

    # Step 1: Load GPTQ model to get quantized layers
    logger.info("Loading GPTQ model: %s", name)
    gptq_model = AutoModelForCausalLM.from_pretrained(name, device_map=device)

    # Step 2: Infer base model name and load specedge custom model
    # e.g., "Qwen/Qwen3-1.7B-GPTQ-Int8" -> "Qwen/Qwen3-1.7B"
    base_name = name.rsplit("-GPTQ", 1)[0]
    logger.info("Loading base model structure: %s", base_name)
    custom_model = Qwen3ForCausalLM.from_pretrained(
        base_name, torch_dtype=torch.float16, device_map=device
    )

    # Step 3: Replace Linear layers with MarlinQuantLinear from GPTQ model
    replaced = 0
    gptq_modules = dict(gptq_model.named_modules())
    for module_name, custom_module in custom_model.named_modules():
        if module_name in gptq_modules:
            gptq_module = gptq_modules[module_name]
            if type(gptq_module).__name__ == "MarlinQuantLinear":
                # Navigate to parent and replace
                parts = module_name.rsplit(".", 1)
                if len(parts) == 2:
                    parent_name, child_name = parts
                    parent = custom_model.get_submodule(parent_name)
                else:
                    parent = custom_model
                    child_name = parts[0]
                setattr(parent, child_name, gptq_module)
                replaced += 1

    logger.info("Replaced %d layers with MarlinQuantLinear", replaced)

    del gptq_model
    torch.cuda.empty_cache()

    custom_model.eval()
    return custom_model


def _load_bnb4_model(name: str, device: torch.device):
    """
    Load a model with bitsandbytes 4-bit quantization by:
    1. Loading model via AutoModelForCausalLM with BitsAndBytesConfig
    2. Loading specedge custom model from the same base model
    3. Swapping nn.Linear layers with Linear4bit from the bnb model
    """
    import logging

    logger = logging.getLogger()

    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    # Step 1: Load bnb 4-bit model
    logger.info("Loading bnb 4-bit model: %s", name)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )
    bnb_model = AutoModelForCausalLM.from_pretrained(
        name, quantization_config=bnb_config, device_map=device
    )

    # Step 2: Load specedge custom model
    logger.info("Loading base model structure: %s", name)
    custom_model = Qwen3ForCausalLM.from_pretrained(
        name, torch_dtype=torch.float16, device_map=device
    )

    # Step 3: Replace Linear layers with Linear4bit from bnb model
    replaced = 0
    bnb_modules = dict(bnb_model.named_modules())
    for module_name, custom_module in custom_model.named_modules():
        if module_name in bnb_modules:
            bnb_module = bnb_modules[module_name]
            if type(bnb_module).__name__ == "Linear4bit":
                parts = module_name.rsplit(".", 1)
                if len(parts) == 2:
                    parent_name, child_name = parts
                    parent = custom_model.get_submodule(parent_name)
                else:
                    parent = custom_model
                    child_name = parts[0]
                setattr(parent, child_name, bnb_module)
                replaced += 1

    logger.info("Replaced %d layers with Linear4bit", replaced)

    del bnb_model
    torch.cuda.empty_cache()

    custom_model.eval()
    return custom_model



def load_tokenizer(name: str):
    tokenizer = AutoTokenizer.from_pretrained(name, legacy=False)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    return tokenizer


def load_dataset(
    name: str, model_name: str | None = None, reasoning: bool | None = False
):
    dataset_name = f"{name.lower()}_prompts"

    try:
        if dataset_name in ("specbench_prompts", "mtbench_prompts", "sprout_prompts"):
            if model_name is None:
                raise ValueError("Model name is required for this dataset.")

            _tokenizer = load_tokenizer(model_name)
            questions = []

            if dataset_name == "specbench_prompts":
                file_path = f"data/{dataset_name}.jsonl"
                with open(file_path, "r") as question_file:
                    for line in question_file:
                        if line:
                            raw_question = json.loads(line)
                            chat = [{"role": "user", "content": raw_question["turns"][0]}]
                            conv = _tokenizer.apply_chat_template(
                                chat,
                                tokenize=False,
                                enable_thinking=reasoning,
                                add_generation_prompt=True,
                            )
                            questions.append(conv)
            elif dataset_name == "sprout_prompts":
                file_path = f"data/{dataset_name}.jsonl"
                with open(file_path, "r") as question_file:
                    for line in question_file:
                        if not line.strip():
                            continue
                        raw_question = json.loads(line)
                        chat = [{"role": "user", "content": raw_question["prompt"]}]
                        conv = _tokenizer.apply_chat_template(
                            chat,
                            tokenize=False,
                            enable_thinking=reasoning,
                            add_generation_prompt=True,
                        )
                        questions.append(conv)
            else:  # mtbench
                file_path = f"data/{dataset_name}.json"
                with open(file_path, "r") as f:
                    data = json.load(f)
                for item in data:
                    raw = item[1]
                    start = raw.find("[INST]") + 6
                    end = raw.find("[/INST]")
                    question = raw[start:end].strip()
                    chat = [{"role": "user", "content": question}]
                    conv = _tokenizer.apply_chat_template(
                        chat,
                        tokenize=False,
                        enable_thinking=reasoning,
                        add_generation_prompt=True,
                    )
                    questions.append(conv)

            return questions

        # Benchmark datasets
        if name.lower() in ("mmlu_pro", "math500", "gsm8k", "gsm8k_fewshot", "humaneval", "ifeval", "aime24", "aime25", "gpqa_diamond"):
            return _load_benchmark_dataset(name.lower(), model_name, reasoning)

        file_path = f"data/{dataset_name}.json"
        with open(file_path, "r") as f:
            dataset = json.load(f)
        return [x[1] for x in dataset]
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Missing `data/{dataset_name}.json` file.") from e


def _load_benchmark_dataset(
    name: str, model_name: str | None = None, reasoning: bool | None = False
):
    """Load benchmark datasets for accuracy evaluation.

    Returns list of formatted prompts (str).
    Ground truth answers are stored in module-level BENCHMARK_ANSWERS dict
    keyed by (dataset_name, index) for accuracy scoring.
    """
    import re as _re
    from datasets import load_dataset as hf_load_dataset

    _tokenizer = load_tokenizer(model_name) if model_name else None
    questions = []
    choices = "ABCDEFGHIJ"

    global BENCHMARK_ANSWERS
    BENCHMARK_ANSWERS = {}

    if name == "mmlu_pro":
        ds = hf_load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        for i, item in enumerate(ds):
            option_text = "\n".join(
                f"{choices[j]}. {opt}" for j, opt in enumerate(item["options"])
            )
            prompt = (
                f"Answer the following multiple choice question. "
                f"Reply with ONLY the letter of the correct answer.\n\n"
                f"Question: {item['question']}\n{option_text}\n\nAnswer: /no_think"
            )
            questions.append(_format_prompt(prompt, _tokenizer, reasoning))
            BENCHMARK_ANSWERS[i] = {
                "type": "mmlu_pro",
                "answer": item["answer"],
            }

    elif name == "math500":
        try:
            ds = hf_load_dataset("ricdomolm/MATH-500", split="test")
        except Exception:
            ds = hf_load_dataset("hendrycks/competition_math", split="test")
        for i, item in enumerate(ds):
            problem = item.get("problem", item.get("question", ""))
            solution = item.get("answer", item.get("solution", ""))
            # Extract ground truth with nested brace support
            ground_truth = _extract_boxed_nested(str(solution)) or str(solution).strip()
            prompt = (
                f"Solve the following math problem. "
                f"Put your final answer in \\boxed{{}}.\n\n"
                f"Problem: {problem}\n\nSolution: /no_think"
            )
            questions.append(_format_prompt(prompt, _tokenizer, reasoning))
            BENCHMARK_ANSWERS[i] = {
                "type": "math500",
                "answer": ground_truth,
            }

    elif name == "gsm8k":
        ds = hf_load_dataset("openai/gsm8k", "main", split="test")
        for i, item in enumerate(ds):
            answer_text = item["answer"]
            gt_match = _re.search(r"####\s*(.+)", answer_text)
            ground_truth = gt_match.group(1).strip().replace(",", "") if gt_match else answer_text.strip()
            prompt = (
                f"Solve the following math problem step by step. "
                f"Give your final numeric answer after '####'.\n\n"
                f"Question: {item['question']}\n\nAnswer: /no_think"
            )
            questions.append(_format_prompt(prompt, _tokenizer, reasoning))
            BENCHMARK_ANSWERS[i] = {
                "type": "gsm8k",
                "answer": ground_truth,
            }

    elif name == "gsm8k_fewshot":
        # 8-shot CoT prompts (data/gsm8k_prompts.json), paired with HF answers by index.
        with open("data/gsm8k_prompts.json") as f:
            fewshot_entries = json.load(f)
        ds = hf_load_dataset("openai/gsm8k", "main", split="test")
        ds_list = list(ds)
        for entry in fewshot_entries:
            idx, prompt_text = entry[0], entry[1]
            answer_text = ds_list[idx]["answer"]
            gt_match = _re.search(r"####\s*(.+)", answer_text)
            ground_truth = gt_match.group(1).strip().replace(",", "") if gt_match else answer_text.strip()
            questions.append(_format_prompt(prompt_text, _tokenizer, reasoning))
            BENCHMARK_ANSWERS[idx] = {
                "type": "gsm8k",
                "answer": ground_truth,
            }

    elif name == "humaneval":
        ds = hf_load_dataset("openai/openai_humaneval", split="test")
        for i, item in enumerate(ds):
            prompt = (
                f"Complete the following Python function. "
                f"Return ONLY the function body, no explanation.\n\n"
                f"{item['prompt']} /no_think"
            )
            questions.append(_format_prompt(prompt, _tokenizer, reasoning))
            BENCHMARK_ANSWERS[i] = {
                "type": "humaneval",
                "prompt": item["prompt"],
                "test": item["test"],
                "entry_point": item["entry_point"],
            }

    elif name == "ifeval":
        ds = hf_load_dataset("google/IFEval", split="train")
        for i, item in enumerate(ds):
            prompt = item["prompt"] + " /no_think"
            questions.append(_format_prompt(prompt, _tokenizer, reasoning))
            BENCHMARK_ANSWERS[i] = {
                "type": "ifeval",
                "instruction_ids": item.get("instruction_id_list", []),
            }

    elif name == "gpqa_diamond":
        ds = hf_load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
        choices = "ABCD"
        for i, item in enumerate(ds):
            options = [item.get(f"Incorrect Answer {j}", "") for j in range(1, 4)]
            options.insert(0, item.get("Correct Answer", ""))
            # Shuffle options deterministically based on index
            import hashlib
            seed = int(hashlib.md5(str(i).encode()).hexdigest(), 16) % (2**32)
            import random as _rng
            r = _rng.Random(seed)
            order = list(range(len(options)))
            r.shuffle(order)
            correct_idx = order.index(0)
            shuffled = [options[j] for j in order]
            option_text = "\n".join(f"{choices[j]}. {opt}" for j, opt in enumerate(shuffled))
            prompt = (
                f"Answer the following multiple choice question. "
                f"Reply with ONLY the letter of the correct answer.\n\n"
                f"Question: {item['Question']}\n{option_text}\n\nAnswer: /no_think"
            )
            questions.append(_format_prompt(prompt, _tokenizer, reasoning))
            BENCHMARK_ANSWERS[i] = {
                "type": "gpqa_diamond",
                "answer": choices[correct_idx],
            }

    elif name in ("aime24", "aime25"):
        ds = hf_load_dataset("Maxwell-Jia/AIME_2024", split="train")
        for i, item in enumerate(ds):
            prompt = (
                f"Solve the following math problem. "
                f"Give your final answer as a single integer.\n\n"
                f"Problem: {item['Problem']}\n\nAnswer: /no_think"
            )
            questions.append(_format_prompt(prompt, _tokenizer, reasoning))
            BENCHMARK_ANSWERS[i] = {
                "type": "aime",
                "answer": str(item["Answer"]).strip(),
            }

    return questions


# Module-level storage for benchmark ground truth
BENCHMARK_ANSWERS = {}


def score_benchmark_answer(req_idx: int, response: str) -> dict | None:
    """Score a generated response against ground truth.

    Returns dict with {correct: bool, type: str} or None if no ground truth.
    """
    import re as _re

    gt = BENCHMARK_ANSWERS.get(req_idx)
    if gt is None:
        return None

    # Strip thinking tags if present
    if "</think>" in response:
        response = response.split("</think>")[-1].strip()

    if gt["type"] == "mmlu_pro":
        resp = response.strip().upper()
        pred = None
        for pattern in [
            r'ANSWER IS\s*\(?([A-J])\)?',
            r'ANSWER:\s*\(?([A-J])\)?',
            r'\(([A-J])\)',
            r'^([A-J])[\.\\s,]',
            r'^([A-J])$',
        ]:
            m = _re.search(pattern, resp)
            if m:
                pred = m.group(1)
                break
        if pred is None:
            pred = resp[:1] if resp else ""
        return {"correct": pred == gt["answer"], "type": "mmlu_pro",
                "pred": pred, "answer": gt["answer"]}

    elif gt["type"] == "math500":
        # Extract from boxed first, then "Answer:" line, then last number
        pred = _extract_boxed_nested(response)
        if pred is None:
            ans_match = _re.search(r"[Aa]nswer:\s*(.+)", response)
            if ans_match:
                pred = ans_match.group(1).strip()
            else:
                numbers = _re.findall(r"-?\d+\.?\d*", response)
                pred = numbers[-1] if numbers else response.strip()
        return {"correct": _normalize_math_answer(pred) == _normalize_math_answer(gt["answer"]),
                "type": "math500", "pred": pred or "", "answer": gt["answer"]}

    elif gt["type"] == "gsm8k":
        # Extract answer: #### on its own line first (most reliable), then boxed, then last number
        hash_matches = _re.findall(r"(?:^|\n)####\s*(-?[\d,]+\.?\d*)", response)
        if hash_matches:
            pred = hash_matches[-1].strip().replace(",", "")
        else:
            boxed = _re.findall(r"boxed\{([^}]+)\}", response)
            if boxed:
                pred = boxed[-1].strip().replace(",", "")
            else:
                numbers = _re.findall(r"-?[\d,]+\.?\d*", response)
                pred = numbers[-1].replace(",", "") if numbers else response.strip()
        return {"correct": pred == gt["answer"], "type": "gsm8k",
                "pred": pred, "answer": gt["answer"]}

    elif gt["type"] == "humaneval":
        full_code = gt["prompt"] + response + "\n" + gt["test"]
        full_code += f"\ncheck({gt['entry_point']})"
        try:
            exec(full_code, {})  # noqa: S102
            return {"correct": True, "type": "humaneval"}
        except Exception:
            return {"correct": False, "type": "humaneval"}

    elif gt["type"] == "ifeval":
        passed = True
        for inst_id in gt["instruction_ids"]:
            inst = str(inst_id).lower()
            if "lowercase" in inst and response != response.lower():
                passed = False
            elif "uppercase" in inst and response != response.upper():
                passed = False
            elif "bullet" in inst and "•" not in response and "- " not in response and "* " not in response:
                passed = False
            elif "json" in inst:
                try:
                    json.loads(response)
                except (json.JSONDecodeError, ValueError):
                    if "{" not in response:
                        passed = False
        return {"correct": passed, "type": "ifeval"}

    elif gt["type"] == "gpqa_diamond":
        resp = response.strip().upper()
        pred = None
        for pattern in [
            r'ANSWER IS\s*\(?([A-D])\)?',
            r'ANSWER:\s*\(?([A-D])\)?',
            r'\(([A-D])\)',
            r'^([A-D])[\.\\s,]',
            r'^([A-D])$',
        ]:
            m = _re.search(pattern, resp)
            if m:
                pred = m.group(1)
                break
        if pred is None:
            pred = resp[:1] if resp else ""
        return {"correct": pred == gt["answer"], "type": "gpqa_diamond",
                "pred": pred, "answer": gt["answer"]}

    elif gt["type"] == "aime":
        numbers = _re.findall(r"-?\d+", response)
        pred = numbers[-1] if numbers else response.strip()
        return {"correct": str(pred).strip() == str(gt["answer"]).strip(),
                "type": "aime", "pred": pred, "answer": gt["answer"]}

    return None


def _extract_boxed_nested(text):
    """Extract content from last \\boxed{...}, handling nested braces."""
    import re as _re
    positions = [m.start() for m in _re.finditer(r'\\?boxed\{', text)]
    if not positions:
        return None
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


def _normalize_math_answer(s):
    """Normalize math answer for comparison."""
    import re as _re
    if s is None:
        return ""
    s = s.strip().replace(" ", "").replace("$", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\;", "")
    frac_match = _re.match(r"^\\?frac\{([^}]+)\}\{([^}]+)\}$", s)
    if frac_match:
        try:
            return str(float(frac_match.group(1)) / float(frac_match.group(2)))
        except (ValueError, ZeroDivisionError):
            pass
    try:
        return str(float(s))
    except ValueError:
        return s


def _format_prompt(prompt: str, tokenizer=None, reasoning=False):
    """Format prompt with chat template if tokenizer available."""
    if tokenizer is not None:
        messages = [{"role": "user", "content": prompt}]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            enable_thinking=reasoning,
            add_generation_prompt=True,
        )
    return prompt


def format_prompt(prompt: str, tokenizer, thinking: bool) -> str:
    """Public chat-template wrapper used by the CARROT router path."""
    return _format_prompt(prompt, tokenizer=tokenizer, reasoning=thinking)


def invert_mask(mask: torch.Tensor):
    if mask.min() == 0:
        min_dtype = torch.finfo(mask.dtype).min
        mask = (mask.eq(0.0)).to(dtype=mask.dtype) * min_dtype
    return mask


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.manual_seed(seed)


def warn_not_commit():
    """
    Warn that there are files that are not committed.
    """
    try:
        # Check if there are uncommitted changes
        result = subprocess.run(
            ["git", "status", "--porcelain"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        )
        if result.stdout.strip():
            indented = result.stdout.replace('\n', '\n  ')
            print(
                "Warning: There are uncommitted changes \n\n"
                f"{indented}"
            )
            proceed = input("Do you want to proceed? (y/N): ")
            if proceed.lower() != "y":
                print("Experiment aborted.")
                exit(0)

    except (subprocess.SubprocessError, FileNotFoundError):
        # If git command fails or git is not installed, silently ignore
        pass


class Timing:
    """
    Time measuring context manager

    Modes:
    - "no-sync": no synchronization
    - "sync": synchronize before and after measuring
    - "event": use torch.cuda.Event for measuring

    Example:
    ```
    with Timing(device="cuda:0", mode="no-sync") as t:
        # do something
    """

    def __init__(
        self,
        device: Optional[Union[torch.device, str]] = None,
        mode="no-sync",
        enabled: bool = True,
    ):
        if mode not in ["no-sync", "sync", "event"]:
            raise ValueError(f"Unsupported mode: {mode}")

        if mode in ["sync", "event"] and device is None:
            raise ValueError("Device must be specified for sync and event modes")

        self.device = device
        self.mode = mode
        self._elapsed = 0.0
        self._enabled = enabled

    def __enter__(self):
        if not self._enabled:
            return self

        if self.mode == "event":
            self.start_event = torch.cuda.Event(enable_timing=True)
            self.end_event = torch.cuda.Event(enable_timing=True)
            self.stream = torch.cuda.default_stream(device=self.device)
            self.start_event.record(self.stream)
        else:
            self.start = time.perf_counter()

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self._enabled:
            return

        if self.mode == "sync":
            torch.cuda.synchronize(self.device)
            self._elapsed = (time.perf_counter() - self.start) * 1000
        elif self.mode == "no-sync":
            self._elapsed = (time.perf_counter() - self.start) * 1000
        elif self.mode == "event":
            self.end_event.record(self.stream)
            torch.cuda.synchronize(self.device)
            self._elapsed = self.start_event.elapsed_time(self.end_event)

    @property
    def elapsed(self):
        return self._elapsed


class Profiler:
    def __init__(self, file_name: str):
        self._file_name = file_name
        self._current_stack = []
        self._stack_time = [0]
        self._traces = []

    @contextmanager
    def trace(self, name: str, mode: str, device: Optional[torch.device] = None):
        self._current_stack.append(name)
        self._stack_time.append(0)

        current_stack_str = ";".join(self._current_stack)

        with Timing(mode=mode, device=device) as timer:
            yield

        elapsed = timer.elapsed

        self._stack_time[-2] -= elapsed  # type: ignore
        self._traces.append((current_stack_str, elapsed + self._stack_time[-1]))
        self._current_stack.pop()
        self._stack_time.pop()

    def close(self):
        file = open(f"{self._file_name}", "w")
        for stack_str, total_time in self._traces:
            file.write(f"{stack_str} {total_time:.6f}\n")
        file.close()


profiler = Profiler("test.prof")


def encode(target: torch.Tensor):
    return target.contiguous().cpu().numpy().tobytes()


def decode(target: bytes, device: torch.device, dtype: torch.dtype, shape):
    return torch.frombuffer(target, dtype=dtype).reshape(shape).to(device=device)


@torch.inference_mode()
def sampler_from_logits(
    logits: torch.Tensor, temperature, top_p=0.8, min_tokens_to_keep=1
):
    """
    Performs token sampling from logits
    using top-p (nucleus) sampling or deterministic selection.
    Args:
        logits (torch.Tensor): Logits from a language model.
        temperature (float): Adjusts distribution sharpness (higher = more random);
        top_p (float): Cumulative probability threshold for top-p sampling.
        min_tokens_to_keep (int): Minimum tokens to keep regardless of top_p.
    Returns: Tuple[torch.Tensor, torch.Tensor]: Indices and logprobs of selected tokens.
    """
    if temperature > 0:
        if temperature != 1:
            scores = logits / temperature  # Apply temperature scaling
        else:
            scores = logits  # Potentially modifies logits if masked_fill_ is used later

        if top_p != 1.0:
            # Sort scores in descending order for top-p sampling
            # For logits [B, T, V], sort along V (dim=-1)
            sorted_logits, sorted_indices = torch.sort(scores, descending=True, dim=-1)
            cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)

            # Create a mask to remove logits not in the top-p
            sorted_indices_to_remove = cumulative_probs <= (1 - top_p)
            # Keep at least min_tokens_to_keep tokens
            # (from the tail of sorted, i.e., lowest probability)
            sorted_indices_to_remove[..., -min_tokens_to_keep:] = False

            # Scatter the indices to the original order and mask the logits
            # For scores [B, T, V], scatter along V (dim=-1)
            indices_to_remove = sorted_indices_to_remove.scatter(
                -1, sorted_indices, sorted_indices_to_remove
            )
            scores.masked_fill_(indices_to_remove, -float("inf"))

        # Sampling from the filtered logits
        probs = torch.softmax(scores, dim=-1)  # probs shape: [B, T, V]

        # Original logits shape prefix (B, T) and vocab size V
        logits_prefix_shape = logits.shape[:-1]
        vocab_size = logits.shape[-1]

        # Reshape probs from [B, T, V] to [B*T, V] for multinomial
        probs_flat = probs.view(-1, vocab_size)

        _ = torch.multinomial(probs_flat, 1)  # warmup, output shape [B*T, 1]
        selection_flat = torch.multinomial(probs_flat, 1)  # output shape [B*T, 1]

        # Reshape selection_flat from [B*T, 1] to [B, T]
        selection = selection_flat.view(logits_prefix_shape)

    else:
        # Greedy selection for temperature == 0
        # logits shape: [B, T, V]
        # selection shape: [B, T]
        selection = torch.argmax(logits, dim=-1)

    return selection
