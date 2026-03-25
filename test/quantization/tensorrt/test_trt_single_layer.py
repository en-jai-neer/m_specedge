"""Test TRTLinear correctness on a single layer."""
import sys
sys.path.insert(0, "src")

import torch
from quantize import TRTLinear

device = "cuda:0"
torch.manual_seed(42)

K, N = 2048, 5632

# Create a linear layer
linear = torch.nn.Linear(K, N, bias=False).half().to(device)
x = torch.randn(1, K, dtype=torch.float16, device=device)

# FP16 reference
with torch.no_grad():
    out_fp16 = linear(x)

# TRT W8A8
trt_linear = TRTLinear(linear, method="w8a8", max_batch=64)

with torch.no_grad():
    out_trt = trt_linear(x)
torch.cuda.synchronize()

print(f"FP16 output:  {out_fp16[0, :8]}")
print(f"TRT output:   {out_trt[0, :8]}")

cos = torch.nn.functional.cosine_similarity(
    out_fp16.float().flatten(), out_trt.float().flatten(), dim=0
).item()
diff = (out_fp16.float() - out_trt.float()).abs()
print(f"\nCosine similarity: {cos:.6f}")
print(f"Max diff: {diff.max().item():.4f}")
print(f"Mean diff: {diff.mean().item():.4f}")
print(f"FP16 range: [{out_fp16.min().item():.4f}, {out_fp16.max().item():.4f}]")
print(f"TRT range:  [{out_trt.min().item():.4f}, {out_trt.max().item():.4f}]")

# Also test with M=33
print(f"\n=== M=33 ===")
x33 = torch.randn(33, K, dtype=torch.float16, device=device)
with torch.no_grad():
    out_fp16_33 = linear(x33)
    out_trt_33 = trt_linear(x33)
torch.cuda.synchronize()

cos33 = torch.nn.functional.cosine_similarity(
    out_fp16_33.float().flatten(), out_trt_33.float().flatten(), dim=0
).item()
print(f"Cosine similarity: {cos33:.6f}")

# Test stream sync issue - does adding sync help?
print(f"\n=== With explicit sync ===")
x2 = torch.randn(1, K, dtype=torch.float16, device=device)
with torch.no_grad():
    out_fp16_2 = linear(x2)
    out_trt_2 = trt_linear(x2)
    torch.cuda.synchronize()  # explicit sync

cos2 = torch.nn.functional.cosine_similarity(
    out_fp16_2.float().flatten(), out_trt_2.float().flatten(), dim=0
).item()
print(f"Cosine similarity (with sync): {cos2:.6f}")
print(f"TRT output sample: {out_trt_2[0, :8]}")
print(f"Has NaN: {out_trt_2.isnan().any().item()}")
print(f"Has Inf: {out_trt_2.isinf().any().item()}")
