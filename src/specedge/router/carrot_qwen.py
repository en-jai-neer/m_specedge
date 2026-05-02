"""CARROT Qwen-FT router.

Uses two fully fine-tuned Qwen3-Embedding-0.6B classifiers (one multi-label
sigmoid head for per-model accuracy Y_hat, one regression head for per-model
output-tokens OT_hat). At inference, scores each candidate model by
 (1-lambda) * Y_hat - lambda * mult * L_hat
where L_hat = IT/prefill + OT_hat/decode, and returns one of
 {"edge", "edge_thinking", "specedge"}.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch

Decision = Literal["edge", "edge_thinking", "specedge"]

_MODEL_TO_DECISION = {
    "Qwen3-1.7B": "edge",
    "Qwen3-1.7B-Thinking": "edge_thinking",
    "Qwen3-14B": "specedge",
}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class CarrotQwenRouter:
    def __init__(
        self,
        checkpoint_dir: str,
        lambda_override: float | None = None,
        prefill_tps_override: dict[str, float] | None = None,
        decode_tps_override: dict[str, float] | None = None,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        ckpt = Path(checkpoint_dir)
        with open(ckpt / "router_meta.json") as f:
            meta = json.load(f)

        self.subset_models: list[str] = meta["subset_models"]
        self.subset_idx: list[int] = meta["subset_idx_in_full_models"]
        self.mult: float = float(meta["mult"])
        self.max_length: int = int(meta.get("max_length", 1024))
        self.ot_mu = np.asarray(meta["ot_mu"], dtype=float)
        self.ot_std = np.asarray(meta["ot_std"], dtype=float)

        prefill = dict(meta["prefill_tps"])
        decode = dict(meta["decode_tps"])
        if prefill_tps_override:
            prefill.update(prefill_tps_override)
        if decode_tps_override:
            decode.update(decode_tps_override)
        self.prefill = np.array([prefill[m] for m in self.subset_models], dtype=float)
        self.decode = np.array([decode[m] for m in self.subset_models], dtype=float)

        if lambda_override is not None:
            self.lam = float(lambda_override)
        elif meta.get("lambda_star") is not None:
            self.lam = float(meta["lambda_star"])
        else:
            self.lam = 0.5

        self.device = torch.device(device)
        base = meta["base_model_name"]
        self.tokenizer = AutoTokenizer.from_pretrained(base)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.perf_model = AutoModelForSequenceClassification.from_pretrained(
            meta["perf_checkpoint"], torch_dtype=dtype
        ).to(self.device).eval()
        self.ot_model = AutoModelForSequenceClassification.from_pretrained(
            meta["ot_checkpoint"], torch_dtype=dtype
        ).to(self.device).eval()
        self.perf_model.config.pad_token_id = self.tokenizer.pad_token_id
        self.ot_model.config.pad_token_id = self.tokenizer.pad_token_id

        self.decisions = [_MODEL_TO_DECISION[m] for m in self.subset_models]

        # warmup (compile + allocate)
        _ = self.route("warmup")

    @torch.inference_mode()
    def _forward(self, model, input_ids, attention_mask) -> np.ndarray:
        out = model(input_ids=input_ids, attention_mask=attention_mask)
        return out.logits.float().cpu().numpy()

    def diagnose(self, prompt: str) -> dict:
        """Return full per-model predictions and scoring, not just the decision."""
        enc = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors="pt",
        ).to(self.device)
        IT = int(enc["input_ids"].shape[1])

        perf_logits = self._forward(self.perf_model, enc["input_ids"], enc["attention_mask"])[0]
        ot_logits = self._forward(self.ot_model, enc["input_ids"], enc["attention_mask"])[0]

        Y_hat = _sigmoid(perf_logits)[self.subset_idx]
        OT_hat = (self.ot_mu + self.ot_std * ot_logits)[self.subset_idx]

        L_hat = IT / self.prefill + OT_hat / self.decode
        score = (1.0 - self.lam) * Y_hat - self.lam * self.mult * L_hat
        idx = int(np.argmax(score))
        return {
            "prompt": prompt,
            "IT": IT,
            "lambda": self.lam,
            "mult": self.mult,
            "subset_models": list(self.subset_models),
            "Y_hat": Y_hat.tolist(),
            "OT_hat": OT_hat.tolist(),
            "prefill_tps": self.prefill.tolist(),
            "decode_tps": self.decode.tolist(),
            "L_hat_s": L_hat.tolist(),
            "score": score.tolist(),
            "selected_idx": idx,
            "selected_model": self.subset_models[idx],
            "decision": self.decisions[idx],
        }

    def route(self, prompt: str) -> Decision:
        return self.diagnose(prompt)["decision"]
