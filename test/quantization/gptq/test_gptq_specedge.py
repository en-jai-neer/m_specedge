"""Test GPTQ model loading through specedge's load_graph_model + GraphEngine."""

import sys
sys.path.insert(0, "/workspace/specedge/src")

import torch
import time
import util

# Test 1: load_graph_model
print("=== Test 1: load_graph_model ===")
model = util.load_graph_model(
    "Qwen/Qwen3-1.7B-GPTQ-Int8",
    torch.device("cuda:0"),
    torch.float16,
    quantize="gptq",
)
print(f"Model type: {type(model).__name__}")
print(f"Model dtype: {model.dtype}")

# Check that MarlinQuantLinear layers are present
marlin_count = sum(
    1 for _, m in model.named_modules()
    if type(m).__name__ == "MarlinQuantLinear"
)
print(f"MarlinQuantLinear layers: {marlin_count}")

# Test 2: GraphEngine
print("\n=== Test 2: GraphEngine ===")
from specedge.engine.graph import GraphEngine

engine = GraphEngine(
    model=model,
    max_len=2048,
    max_n_beams=32,
    use_cuda_graph=False,
)
print("GraphEngine created")

# Test forward through engine
input_ids = torch.randint(0, 1000, (1, 1), device="cuda")
position_ids = torch.zeros(1, 1, dtype=torch.long, device="cuda")
cache_batch_indices = torch.zeros(1, dtype=torch.long, device="cuda")
cache_seq_indices = torch.zeros(1, dtype=torch.long, device="cuda")
attention_mask = torch.ones(1, 1, 1, 2048, dtype=torch.float16, device="cuda")

logits = engine.forward(
    input_ids=input_ids,
    position_ids=position_ids,
    cache_batch_indices=cache_batch_indices,
    cache_seq_indices=cache_seq_indices,
    attention_mask=attention_mask,
)
print(f"Engine forward OK, logits shape: {logits.shape}")
print(f"Logits sample: {logits[0, 0, :5]}")

# Test 3: benchmark
print("\n=== Test 3: benchmark (M=1) ===")
for _ in range(5):
    engine.forward(
        input_ids=input_ids,
        position_ids=position_ids,
        cache_batch_indices=cache_batch_indices,
        cache_seq_indices=cache_seq_indices,
        attention_mask=attention_mask,
    )
torch.cuda.synchronize()

t0 = time.time()
n = 20
for _ in range(n):
    engine.forward(
        input_ids=input_ids,
        position_ids=position_ids,
        cache_batch_indices=cache_batch_indices,
        cache_seq_indices=cache_seq_indices,
        attention_mask=attention_mask,
    )
torch.cuda.synchronize()
avg = (time.time() - t0) / n * 1000
print(f"Engine forward (M=1): {avg:.1f}ms")

# M=33
print("\n=== Test 4: benchmark (M=32) ===")
input_ids_33 = torch.randint(0, 1000, (1, 32), device="cuda")
position_ids_33 = torch.arange(32, device="cuda").unsqueeze(0)
cache_batch_indices_33 = torch.zeros(32, dtype=torch.long, device="cuda")
cache_seq_indices_33 = torch.arange(32, dtype=torch.long, device="cuda")
attention_mask_33 = torch.ones(1, 1, 32, 2048, dtype=torch.float16, device="cuda")
attention_mask_33[..., 32:] = 0

for _ in range(5):
    engine.forward(
        input_ids=input_ids_33,
        position_ids=position_ids_33,
        cache_batch_indices=cache_batch_indices_33,
        cache_seq_indices=cache_seq_indices_33,
        attention_mask=attention_mask_33,
    )
torch.cuda.synchronize()

t0 = time.time()
for _ in range(n):
    engine.forward(
        input_ids=input_ids_33,
        position_ids=position_ids_33,
        cache_batch_indices=cache_batch_indices_33,
        cache_seq_indices=cache_seq_indices_33,
        attention_mask=attention_mask_33,
    )
torch.cuda.synchronize()
avg33 = (time.time() - t0) / n * 1000
print(f"Engine forward (M=33): {avg33:.1f}ms")

print(f"\nMemory: {torch.cuda.memory_allocated()/1024**2:.0f}MB")
print("ALL TESTS PASSED")
