"""Test torch.compile + manual Int8Linear on Jetson."""
import sys
sys.path.insert(0, "src")

import time
import torch
import util
from model.cache import KVCache

MODEL_NAME = "Qwen/Qwen3-1.7B"
DEVICE = "cuda:0"
MAX_LEN = 512
PROMPT = "The capital of France is"

tokenizer = util.load_tokenizer(MODEL_NAME)
input_ids = tokenizer.encode(PROMPT, return_tensors="pt").to(DEVICE)
seq_len = input_ids.size(-1)


def build_inputs(seq_len):
    position_ids = torch.arange(seq_len, device=DEVICE).unsqueeze(0)
    cache_batch_indices = torch.zeros(seq_len, dtype=torch.long, device=DEVICE)
    cache_seq_indices = torch.arange(seq_len, dtype=torch.long, device=DEVICE)
    attention_mask = torch.ones((1, 1, seq_len, MAX_LEN), dtype=torch.float16, device=DEVICE)
    causal = torch.ones((seq_len, seq_len), device=DEVICE).tril()
    attention_mask[0, 0, :seq_len, :seq_len] = causal
    attention_mask = util.invert_mask(attention_mask)
    return position_ids, cache_batch_indices, cache_seq_indices, attention_mask


def make_kv(model):
    return KVCache(
        config=model.config, batch_size=1, max_n_beams=1,
        max_len=MAX_LEN, device=DEVICE, dtype=torch.float16,
    )


def run_forward(model, input_ids, kv):
    position_ids, cache_batch_indices, cache_seq_indices, attention_mask = build_inputs(input_ids.size(-1))
    logits, _ = model.forward(
        input_ids=input_ids,
        position_ids=position_ids,
        cache_batch_indices=cache_batch_indices,
        cache_seq_indices=cache_seq_indices,
        attention_mask=attention_mask,
        past_key_values=kv,
    )
    return logits[0]


def benchmark(model, input_ids, n=10):
    """Time n forward passes."""
    # Warmup
    for _ in range(3):
        kv = make_kv(model)
        run_forward(model, input_ids, kv)
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(n):
        kv = make_kv(model)
        run_forward(model, input_ids, kv)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / n * 1000
    return elapsed


# 1) FP16 baseline
print("--- FP16 ---")
model_fp16 = util.load_graph_model(MODEL_NAME, DEVICE, torch.float16)
with torch.inference_mode():
    logits_fp16 = run_forward(model_fp16, input_ids, make_kv(model_fp16))
    fp16_time = benchmark(model_fp16, input_ids)
print(f"Top-5: {[tokenizer.decode(t) for t in logits_fp16[-1].topk(5).indices.tolist()]}")
print(f"Time: {fp16_time:.1f} ms")
del model_fp16
torch.cuda.empty_cache()

# 2) Manual INT8 (no compile)
print("\n--- INT8 (manual, no compile) ---")
model_int8 = util.load_graph_model(MODEL_NAME, DEVICE, torch.float16)
util._quantize_int8(model_int8)
with torch.inference_mode():
    logits_int8 = run_forward(model_int8, input_ids, make_kv(model_int8))
    int8_time = benchmark(model_int8, input_ids)
print(f"Top-5: {[tokenizer.decode(t) for t in logits_int8[-1].topk(5).indices.tolist()]}")
print(f"Time: {int8_time:.1f} ms")
del model_int8
torch.cuda.empty_cache()

# 3) Manual INT8 + torch.compile
print("\n--- INT8 (manual + torch.compile) ---")
model_int8c = util.load_graph_model(MODEL_NAME, DEVICE, torch.float16)
util._quantize_int8(model_int8c)
model_int8c = torch.compile(model_int8c, mode="max-autotune")
print("Compiling (first run will be slow)...")
with torch.inference_mode():
    logits_int8c = run_forward(model_int8c, input_ids, make_kv(model_int8c))
    int8c_time = benchmark(model_int8c, input_ids)
print(f"Top-5: {[tokenizer.decode(t) for t in logits_int8c[-1].topk(5).indices.tolist()]}")
print(f"Time: {int8c_time:.1f} ms")

print(f"\n--- Summary ---")
print(f"FP16:              {fp16_time:.1f} ms")
print(f"INT8 (manual):     {int8_time:.1f} ms ({int8_time/fp16_time:.2f}x)")
print(f"INT8 (compiled):   {int8c_time:.1f} ms ({int8c_time/fp16_time:.2f}x)")
