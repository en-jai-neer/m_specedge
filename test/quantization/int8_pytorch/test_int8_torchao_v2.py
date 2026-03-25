"""Test torchao Int8WeightOnlyConfig v2 on Jetson."""
import sys
sys.path.insert(0, "src")

import torch
import torchao
print(f"torchao version: {torchao.__version__}")

from torchao.quantization import Int8WeightOnlyConfig, quantize_
from model.qwen3 import Qwen3ForCausalLM
import util
from model.cache import KVCache

MODEL_NAME = "Qwen/Qwen3-1.7B"
DEVICE = "cuda:0"
MAX_LEN = 512
PROMPT = "The capital of France is"

tokenizer = util.load_tokenizer(MODEL_NAME)
input_ids = tokenizer.encode(PROMPT, return_tensors="pt").to(DEVICE)
seq_len = input_ids.size(-1)

# Try v2
print("\n--- Loading model + Int8WeightOnlyConfig(version=2) ---")
model = Qwen3ForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map=DEVICE)
try:
    quantize_(model, Int8WeightOnlyConfig(version=2))
    print("v2 quantization succeeded")
except Exception as e:
    print(f"v2 failed: {e}")
    print("\n--- Trying default (v1) with debug ---")
    model = Qwen3ForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map=DEVICE)
    quantize_(model, Int8WeightOnlyConfig())

model.eval()

# Build inputs
kv = KVCache(
    config=model.config, batch_size=1, max_n_beams=1,
    max_len=MAX_LEN, device=DEVICE, dtype=torch.float16,
)
position_ids = torch.arange(seq_len, device=DEVICE).unsqueeze(0)
cache_batch_indices = torch.zeros(seq_len, dtype=torch.long, device=DEVICE)
cache_seq_indices = torch.arange(seq_len, dtype=torch.long, device=DEVICE)
attention_mask = torch.ones((1, 1, seq_len, MAX_LEN), dtype=torch.float16, device=DEVICE)
causal = torch.ones((seq_len, seq_len), device=DEVICE).tril()
attention_mask[0, 0, :seq_len, :seq_len] = causal
attention_mask = util.invert_mask(attention_mask)

with torch.inference_mode():
    logits, _ = model.forward(
        input_ids=input_ids,
        position_ids=position_ids,
        cache_batch_indices=cache_batch_indices,
        cache_seq_indices=cache_seq_indices,
        attention_mask=attention_mask,
        past_key_values=kv,
    )

logits = logits[0]
print(f"\nHas NaN: {logits.isnan().any().item()}")
print(f"Has Inf: {logits.isinf().any().item()}")
print(f"Logit range: [{logits.min().item():.2f}, {logits.max().item():.2f}]")
top5 = logits[-1].topk(5)
print(f"Top-5: {[tokenizer.decode(t) for t in top5.indices.tolist()]}")
print(f"Top-5 values: {top5.values.tolist()}")
