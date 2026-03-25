"""Benchmark torch._int_mm (W8A8 INT8 tensor core) vs FP16 cuBLAS on Jetson."""
import torch
import time

device = "cuda:0"
torch.manual_seed(42)


def bench(fn, warmup=10, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1000


# Check torch._int_mm availability (requires M > 16)
print("=== torch._int_mm availability ===")
try:
    x_test = torch.randint(-128, 127, (17, 128), dtype=torch.int8, device=device)
    w_test = torch.randint(-128, 127, (128, 64), dtype=torch.int8, device=device)
    out_test = torch._int_mm(x_test, w_test)
    print(f"OK: output shape={out_test.shape}, dtype={out_test.dtype}")
    print(f"NOTE: torch._int_mm requires M > 16. For M=1, we pad to 17.")
except Exception as e:
    print(f"FAILED: {e}")
    exit(1)


def int_mm_padded(x_int8, w_int8):
    """torch._int_mm with padding for M <= 16."""
    M = x_int8.shape[0]
    if M <= 16:
        pad_size = 17 - M
        x_padded = torch.zeros(17, x_int8.shape[1], dtype=torch.int8, device=x_int8.device)
        x_padded[:M] = x_int8
        out = torch._int_mm(x_padded, w_int8)
        return out[:M]
    return torch._int_mm(x_int8, w_int8)

# Qwen3-1.7B layer shapes: (in_features, out_features)
# nn.Linear stores weight as [out, in], but _int_mm needs [M,K] x [K,N]
configs = [
    ("q_proj",    2048, 2048),
    ("k_proj",    2048, 1024),
    ("v_proj",    2048, 1024),
    ("o_proj",    2048, 2048),
    ("gate_proj", 2048, 5632),
    ("up_proj",   2048, 5632),
    ("down_proj", 5632, 2048),
    ("lm_head",   2048, 151936),
]

for M in [1, 33]:
    print(f"\n=== M={M} ===")
    print(f"{'layer':<12} {'K':>6} {'N':>6} | {'FP16':>8} {'_int_mm':>8} | {'speedup':>8}")
    print("-" * 60)

    for name, K, N in configs:
        # FP16 baseline: [M, K] x [K, N]
        x_fp16 = torch.randn(M, K, dtype=torch.float16, device=device)
        w_fp16 = torch.randn(K, N, dtype=torch.float16, device=device)
        t_fp16 = bench(lambda: x_fp16 @ w_fp16)

        # INT8: [M, K] x [K, N] -> [M, N] in INT32
        x_int8 = torch.randint(-128, 127, (M, K), dtype=torch.int8, device=device)
        w_int8 = torch.randint(-128, 127, (K, N), dtype=torch.int8, device=device)

        try:
            t_int8 = bench(lambda: int_mm_padded(x_int8, w_int8))
            speedup = t_fp16 / t_int8
            print(f"{name:<12} {K:>6} {N:>6} | {t_fp16:>7.3f}ms {t_int8:>7.3f}ms | {speedup:>7.2f}x")
        except Exception as e:
            print(f"{name:<12} {K:>6} {N:>6} | {t_fp16:>7.3f}ms  FAILED  | {e}")

# Correctness check: compare _int_mm with manual FP16 matmul
print(f"\n=== Correctness check ===")
K, N = 2048, 2048
x_fp16 = torch.randn(1, K, dtype=torch.float16, device=device)
w_fp16 = torch.randn(N, K, dtype=torch.float16, device=device)

# Quantize
sx = x_fp16.abs().amax() / 127.0
sw = w_fp16.abs().amax(dim=1) / 127.0

x_int8 = (x_fp16 / sx).round().clamp(-128, 127).to(torch.int8)
w_int8 = (w_fp16 / sw.unsqueeze(1)).round().clamp(-128, 127).to(torch.int8)

# _int_mm: [1, K] x [K, N] (need to transpose weight, pad M to 17)
out_int32 = int_mm_padded(x_int8, w_int8.T)  # [1, N]
out_dequant = out_int32.float() * (sx * sw).unsqueeze(0)

# FP16 reference
out_fp16 = (x_fp16 @ w_fp16.T).float()

cos = torch.nn.functional.cosine_similarity(
    out_fp16.flatten(), out_dequant.flatten(), dim=0
).item()
print(f"Cosine similarity (FP16 vs _int_mm dequant): {cos:.6f}")
