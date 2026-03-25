"""Test TRT W8A8 quantization on Qwen3-1.7B draft model."""
import sys
import time

sys.path.insert(0, "src")

import torch
from model.qwen3 import Qwen3ForCausalLM
from model.cache import KVCache
from quantize import quantize_model

device = "cuda:0"
torch.manual_seed(42)

print("=== Loading Qwen3-1.7B in FP16 ===")
model = Qwen3ForCausalLM.from_pretrained(
    "Qwen/Qwen3-1.7B", torch_dtype=torch.float16, device_map=device
)
model.eval()

# Setup KV cache and inputs
config = model.config
max_n_beams = 32
max_len = 256
seq_len = 1

kv_cache = KVCache(
    config=config,
    batch_size=1,
    max_n_beams=max_n_beams,
    max_len=max_len,
    device=device,
    dtype=torch.float16,
)

# Simulate a single-token decode step (M=1 beam)
input_ids = torch.randint(0, config.vocab_size, (1, seq_len), device=device)
position_ids = torch.zeros(1, seq_len, dtype=torch.long, device=device)
cache_batch_indices = torch.zeros(seq_len, dtype=torch.long, device=device)
cache_seq_indices = torch.arange(seq_len, dtype=torch.long, device=device)
attention_mask = torch.zeros(1, 1, seq_len, max_len, dtype=torch.float16, device=device)
attention_mask[:, :, :, :seq_len] = 1.0

# Invert mask
min_dtype = torch.finfo(torch.float16).min
attention_mask = (attention_mask.eq(0.0)).to(dtype=torch.float16) * min_dtype

# Set kv_cache seq_indices to match seq_len
kv_cache.seq_indices = kv_cache.seq_indices[:seq_len]


def bench_forward(model, warmup=3, iters=20):
    for _ in range(warmup):
        with torch.inference_mode():
            model.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_batch_indices=cache_batch_indices,
                cache_seq_indices=cache_seq_indices,
                attention_mask=attention_mask,
                past_key_values=kv_cache,
            )
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        with torch.inference_mode():
            logits, _ = model.forward(
                input_ids=input_ids,
                position_ids=position_ids,
                cache_batch_indices=cache_batch_indices,
                cache_seq_indices=cache_seq_indices,
                attention_mask=attention_mask,
                past_key_values=kv_cache,
            )
    torch.cuda.synchronize()
    t = (time.perf_counter() - start) / iters * 1000
    return t, logits


# FP16 baseline
print("\n=== FP16 Baseline ===")
t_fp16, logits_fp16 = bench_forward(model)
print(f"FP16 forward: {t_fp16:.1f} ms")
print(f"Logits shape: {logits_fp16.shape}, sample: {logits_fp16[0, 0, :5]}")

# Save FP16 logits for comparison
logits_fp16_saved = logits_fp16.clone()

# TRT W8A8 quantization
print("\n=== Applying TRT W8A8 quantization ===")
print("(First run builds TRT engines - this takes a while)")
start = time.perf_counter()
n_replaced = quantize_model(model, method="w8a8", max_batch=max_n_beams)
build_time = time.perf_counter() - start
print(f"Replaced {n_replaced} layers in {build_time:.1f}s")

# Reset KV cache
kv_cache.clear()

# TRT W8A8 benchmark
print("\n=== TRT W8A8 ===")
t_trt, logits_trt = bench_forward(model)
print(f"TRT W8A8 forward: {t_trt:.1f} ms")
print(f"Speedup: {t_fp16 / t_trt:.2f}x")
print(f"Logits shape: {logits_trt.shape}, sample: {logits_trt[0, 0, :5]}")

# Correctness
cos_sim = torch.nn.functional.cosine_similarity(
    logits_fp16_saved.float().flatten(),
    logits_trt.float().flatten(),
    dim=0,
).item()
print(f"\nCosine similarity (FP16 vs TRT W8A8): {cos_sim:.6f}")

# Top-1 match
top1_fp16 = logits_fp16_saved.argmax(dim=-1)
top1_trt = logits_trt.argmax(dim=-1)
match = (top1_fp16 == top1_trt).float().mean().item()
print(f"Top-1 match: {match * 100:.1f}%")

print("\nDone.")
