"""Test fused MLP quantization on full Qwen3-1.7B model."""
import sys
sys.path.insert(0, "src")

import time
import torch

device = "cuda:0"
torch.manual_seed(42)

from model.qwen3 import Qwen3ForCausalLM
from model.cache import KVCache
from quantize import quantize_model


def bench(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1000


# Load model FP16
print("Loading Qwen3-1.7B FP16...")
model = Qwen3ForCausalLM.from_pretrained(
    "Qwen/Qwen3-1.7B", torch_dtype=torch.float16, device_map=device
)
model.eval()

config = model.config
max_len = 256
max_n_beams = 32

kv_cache = KVCache(
    config=config, batch_size=1, max_n_beams=max_n_beams,
    max_len=max_len, device=device, dtype=torch.float16,
)

# FP16 baseline
print("\n=== FP16 Baseline ===")
seq_len = 1
input_ids = torch.randint(0, config.vocab_size, (1, seq_len), device=device)
position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
cache_batch_indices = torch.zeros(seq_len, dtype=torch.long, device=device)
cache_seq_indices = torch.arange(seq_len, dtype=torch.long, device=device)
attention_mask = torch.zeros(1, 1, seq_len, max_len, dtype=torch.float16, device=device)
min_dtype = torch.finfo(torch.float16).min
attention_mask[:, :, :, seq_len:] = min_dtype

kv_cache.seq_indices = kv_cache.seq_indices[:seq_len]

with torch.inference_mode():
    out_fp16 = model.forward(
        input_ids=input_ids,
        position_ids=position_ids,
        cache_batch_indices=cache_batch_indices,
        cache_seq_indices=cache_seq_indices,
        attention_mask=attention_mask,
        past_key_values=kv_cache,
    )[0]

def fp16_forward():
    model.forward(
        input_ids=input_ids,
        position_ids=position_ids,
        cache_batch_indices=cache_batch_indices,
        cache_seq_indices=cache_seq_indices,
        attention_mask=attention_mask,
        past_key_values=kv_cache,
    )

t_fp16 = bench(fp16_forward)
print(f"  FP16 forward: {t_fp16:.3f} ms")
print(f"  Output shape: {out_fp16.shape}")
print(f"  Output sample: {out_fp16[0, 0, :5]}")

# Quantize MLPs
print("\n=== Applying Fused MLP W8A8 Quantization ===")
n = quantize_model(model, method="w8a8", max_batch=max_n_beams, mode="fused_mlp")
print(f"Replaced {n} MLP blocks")

# Reset KV cache for quantized model
kv_cache2 = KVCache(
    config=config, batch_size=1, max_n_beams=max_n_beams,
    max_len=max_len, device=device, dtype=torch.float16,
)
kv_cache2.seq_indices = kv_cache2.seq_indices[:seq_len]

with torch.inference_mode():
    out_quant = model.forward(
        input_ids=input_ids,
        position_ids=position_ids,
        cache_batch_indices=cache_batch_indices,
        cache_seq_indices=cache_seq_indices,
        attention_mask=attention_mask,
        past_key_values=kv_cache2,
    )[0]

def quant_forward():
    model.forward(
        input_ids=input_ids,
        position_ids=position_ids,
        cache_batch_indices=cache_batch_indices,
        cache_seq_indices=cache_seq_indices,
        attention_mask=attention_mask,
        past_key_values=kv_cache2,
    )

t_quant = bench(quant_forward)

# Compare
cos = torch.nn.functional.cosine_similarity(
    out_fp16.float().flatten(), out_quant.float().flatten(), dim=0
).item()

print(f"\n=== Results ===")
print(f"  FP16:           {t_fp16:.3f} ms")
print(f"  Fused MLP W8A8: {t_quant:.3f} ms")
print(f"  Speedup:        {t_fp16/t_quant:.2f}x")
print(f"  Cosine sim:     {cos:.6f}")
print(f"  Quant output:   {out_quant[0, 0, :5]}")
print(f"  FP16 output:    {out_fp16[0, 0, :5]}")
