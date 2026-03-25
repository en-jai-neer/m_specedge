"""Test if GPTQ MarlinQuantLinear works with CUDA graphs."""

import sys
sys.path.insert(0, "/workspace/specedge/src")

import torch
import time
import util
from specedge.engine.graph import GraphEngine

# Load GPTQ model
print("Loading GPTQ model...")
model = util.load_graph_model(
    "Qwen/Qwen3-1.7B-GPTQ-Int8",
    torch.device("cuda:0"),
    torch.float16,
    quantize="gptq",
)

# Test 1: Without CUDA graph
print("\n=== Without CUDA graph ===")
engine_no_graph = GraphEngine(
    model=model, max_len=2048, max_n_beams=32, use_cuda_graph=False,
)

input_ids = torch.randint(0, 1000, (1, 1), device="cuda")
position_ids = torch.zeros(1, 1, dtype=torch.long, device="cuda")
cache_batch = torch.zeros(1, dtype=torch.long, device="cuda")
cache_seq = torch.zeros(1, dtype=torch.long, device="cuda")
attn_mask = torch.ones(1, 1, 1, 2048, dtype=torch.float16, device="cuda")

for _ in range(5):
    engine_no_graph.forward(input_ids=input_ids, position_ids=position_ids,
        cache_batch_indices=cache_batch, cache_seq_indices=cache_seq,
        attention_mask=attn_mask)
torch.cuda.synchronize()

t0 = time.time()
for _ in range(20):
    engine_no_graph.forward(input_ids=input_ids, position_ids=position_ids,
        cache_batch_indices=cache_batch, cache_seq_indices=cache_seq,
        attention_mask=attn_mask)
torch.cuda.synchronize()
no_graph_ms = (time.time() - t0) / 20 * 1000
print(f"M=1: {no_graph_ms:.1f}ms")

del engine_no_graph
torch.cuda.empty_cache()

# Test 2: With CUDA graph
print("\n=== With CUDA graph ===")
try:
    engine_graph = GraphEngine(
        model=model, max_len=2048, max_n_beams=32, use_cuda_graph=True,
    )

    for _ in range(5):
        engine_graph.forward(input_ids=input_ids, position_ids=position_ids,
            cache_batch_indices=cache_batch, cache_seq_indices=cache_seq,
            attention_mask=attn_mask)
    torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(20):
        engine_graph.forward(input_ids=input_ids, position_ids=position_ids,
            cache_batch_indices=cache_batch, cache_seq_indices=cache_seq,
            attention_mask=attn_mask)
    torch.cuda.synchronize()
    graph_ms = (time.time() - t0) / 20 * 1000
    print(f"M=1: {graph_ms:.1f}ms")
    print(f"Speedup from CUDA graph: {no_graph_ms/graph_ms:.2f}x")
except Exception as e:
    print(f"CUDA graph FAILED: {e}")
    import traceback; traceback.print_exc()

print(f"\nMemory: {torch.cuda.memory_allocated()/1024**2:.0f}MB")
