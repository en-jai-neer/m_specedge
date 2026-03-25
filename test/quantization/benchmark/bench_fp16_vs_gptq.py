"""Compare FP16 vs GPTQ Marlin, both with CUDA graphs, on Jetson."""

import sys
sys.path.insert(0, "/workspace/specedge/src")

import torch
import time
import util
from specedge.engine.graph import GraphEngine


def bench_engine(engine, input_ids, position_ids, cache_batch, cache_seq, attn_mask, n=50, warmup=10):
    for _ in range(warmup):
        engine.forward(input_ids=input_ids, position_ids=position_ids,
            cache_batch_indices=cache_batch, cache_seq_indices=cache_seq,
            attention_mask=attn_mask)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        engine.forward(input_ids=input_ids, position_ids=position_ids,
            cache_batch_indices=cache_batch, cache_seq_indices=cache_seq,
            attention_mask=attn_mask)
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


# Inputs
def make_inputs(M):
    return {
        "input_ids": torch.randint(0, 1000, (1, M), device="cuda"),
        "position_ids": torch.arange(M, device="cuda").unsqueeze(0),
        "cache_batch": torch.zeros(M, dtype=torch.long, device="cuda"),
        "cache_seq": torch.arange(M, dtype=torch.long, device="cuda"),
        "attn_mask": torch.ones(1, 1, M, 2048, dtype=torch.float16, device="cuda"),
    }

inputs_1 = make_inputs(1)
inputs_32 = make_inputs(32)

# ==================
# FP16
# ==================
print("=== Loading FP16 model ===")
model_fp16 = util.load_graph_model(
    "Qwen/Qwen3-1.7B", torch.device("cuda:0"), torch.float16,
)
mem_fp16 = torch.cuda.memory_allocated() / 1024**2

# FP16 without CUDA graph
engine_fp16_no = GraphEngine(model=model_fp16, max_len=2048, max_n_beams=32, use_cuda_graph=False)
fp16_no_1 = bench_engine(engine_fp16_no, **inputs_1)
fp16_no_32 = bench_engine(engine_fp16_no, **inputs_32)
del engine_fp16_no; torch.cuda.empty_cache()

# FP16 with CUDA graph
engine_fp16 = GraphEngine(model=model_fp16, max_len=2048, max_n_beams=32, use_cuda_graph=True)
fp16_1 = bench_engine(engine_fp16, **inputs_1)
fp16_32 = bench_engine(engine_fp16, **inputs_32)
del engine_fp16, model_fp16; torch.cuda.empty_cache()

# ==================
# GPTQ
# ==================
print("\n=== Loading GPTQ model ===")
model_gptq = util.load_graph_model(
    "Qwen/Qwen3-1.7B-GPTQ-Int8", torch.device("cuda:0"), torch.float16, quantize="gptq",
)
mem_gptq = torch.cuda.memory_allocated() / 1024**2

# GPTQ without CUDA graph
engine_gptq_no = GraphEngine(model=model_gptq, max_len=2048, max_n_beams=32, use_cuda_graph=False)
gptq_no_1 = bench_engine(engine_gptq_no, **inputs_1)
gptq_no_32 = bench_engine(engine_gptq_no, **inputs_32)
del engine_gptq_no; torch.cuda.empty_cache()

# GPTQ with CUDA graph
engine_gptq = GraphEngine(model=model_gptq, max_len=2048, max_n_beams=32, use_cuda_graph=True)
gptq_1 = bench_engine(engine_gptq, **inputs_1)
gptq_32 = bench_engine(engine_gptq, **inputs_32)
del engine_gptq, model_gptq; torch.cuda.empty_cache()

# ==================
# Results
# ==================
print("\n" + "=" * 65)
print(f"{'':20} {'FP16':>12} {'GPTQ Marlin':>12} {'Speedup':>10}")
print("=" * 65)
print(f"{'No graph M=1':20} {fp16_no_1:>10.1f}ms {gptq_no_1:>10.1f}ms {fp16_no_1/gptq_no_1:>9.2f}x")
print(f"{'No graph M=32':20} {fp16_no_32:>10.1f}ms {gptq_no_32:>10.1f}ms {fp16_no_32/gptq_no_32:>9.2f}x")
print(f"{'CUDA graph M=1':20} {fp16_1:>10.1f}ms {gptq_1:>10.1f}ms {fp16_1/gptq_1:>9.2f}x")
print(f"{'CUDA graph M=32':20} {fp16_32:>10.1f}ms {gptq_32:>10.1f}ms {fp16_32/gptq_32:>9.2f}x")
print(f"{'Memory':20} {mem_fp16:>9.0f}MB {mem_gptq:>9.0f}MB {mem_fp16/mem_gptq:>9.2f}x")
print("=" * 65)
