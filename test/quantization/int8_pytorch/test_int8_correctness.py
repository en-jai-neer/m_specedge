"""Verify _weight_int8pack_mm correctness on Jetson."""
import torch

torch.manual_seed(42)
device = "cuda:0"

# Small test: (M, K) x (N, K)^T = (M, N)
M, K, N = 4, 128, 64

x = torch.randn(M, K, dtype=torch.float16, device=device)
w_fp16 = torch.randn(N, K, dtype=torch.float16, device=device)

# Quantize weight manually
scale = w_fp16.abs().amax(dim=1) / 127.0
scale = scale.clamp(min=1e-8)
w_int8 = (w_fp16 / scale.unsqueeze(1)).round().clamp(-128, 127).to(torch.int8)

# Method 1: FP16 matmul (ground truth)
out_fp16 = x @ w_fp16.T

# Method 2: Manual dequant + matmul
w_dequant = w_int8.float() * scale.unsqueeze(1).float()
out_manual = (x.float() @ w_dequant.T).half()

# Method 3: _weight_int8pack_mm
out_pack = torch._weight_int8pack_mm(x, w_int8, scale.to(w_fp16.dtype))

print("=== Small matrix test ===")
print(f"FP16 output:\n{out_fp16[0, :8]}")
print(f"Manual dequant:\n{out_manual[0, :8]}")
print(f"_weight_int8pack_mm:\n{out_pack[0, :8]}")

# Compare
diff_manual = (out_fp16.float() - out_manual.float()).abs()
diff_pack = (out_fp16.float() - out_pack.float()).abs()
diff_pack_vs_manual = (out_manual.float() - out_pack.float()).abs()

print(f"\nFP16 vs manual dequant  - max diff: {diff_manual.max().item():.4f}, mean: {diff_manual.mean().item():.4f}")
print(f"FP16 vs _int8pack_mm   - max diff: {diff_pack.max().item():.4f}, mean: {diff_pack.mean().item():.4f}")
print(f"manual vs _int8pack_mm - max diff: {diff_pack_vs_manual.max().item():.4f}, mean: {diff_pack_vs_manual.mean().item():.4f}")

has_nan = out_pack.isnan().any().item()
has_inf = out_pack.isinf().any().item()
print(f"\n_int8pack_mm has NaN: {has_nan}, has Inf: {has_inf}")

# Larger test (closer to real model dimensions)
print("\n=== Large matrix test (like a real linear layer) ===")
M2, K2, N2 = 1, 2048, 4096

x2 = torch.randn(M2, K2, dtype=torch.float16, device=device)
w2_fp16 = torch.randn(N2, K2, dtype=torch.float16, device=device)

scale2 = w2_fp16.abs().amax(dim=1) / 127.0
scale2 = scale2.clamp(min=1e-8)
w2_int8 = (w2_fp16 / scale2.unsqueeze(1)).round().clamp(-128, 127).to(torch.int8)

out2_fp16 = x2 @ w2_fp16.T
w2_dequant = w2_int8.float() * scale2.unsqueeze(1).float()
out2_manual = (x2.float() @ w2_dequant.T).half()
out2_pack = torch._weight_int8pack_mm(x2, w2_int8, scale2.to(w2_fp16.dtype))

diff2_manual = (out2_fp16.float() - out2_manual.float()).abs()
diff2_pack = (out2_fp16.float() - out2_pack.float()).abs()
diff2_pack_vs_manual = (out2_manual.float() - out2_pack.float()).abs()

print(f"FP16 vs manual dequant  - max diff: {diff2_manual.max().item():.4f}, mean: {diff2_manual.mean().item():.4f}")
print(f"FP16 vs _int8pack_mm   - max diff: {diff2_pack.max().item():.4f}, mean: {diff2_pack.mean().item():.4f}")
print(f"manual vs _int8pack_mm - max diff: {diff2_pack_vs_manual.max().item():.4f}, mean: {diff2_pack_vs_manual.mean().item():.4f}")

has_nan2 = out2_pack.isnan().any().item()
has_inf2 = out2_pack.isinf().any().item()
print(f"_int8pack_mm has NaN: {has_nan2}, has Inf: {has_inf2}")

# Cosine similarity
cos = torch.nn.functional.cosine_similarity(out2_manual.float(), out2_pack.float()).mean().item()
print(f"Cosine similarity (manual vs pack): {cos:.6f}")
