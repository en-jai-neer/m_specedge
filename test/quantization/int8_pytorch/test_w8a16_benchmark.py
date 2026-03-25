"""Benchmark W8A16 approaches on Jetson."""
import torch
import time

device = "cuda:0"
torch.manual_seed(42)

# Simulate 1.7B model's typical linear layer sizes
configs = [
    ("q_proj", 1, 2048, 2048),
    ("mlp_up", 1, 2048, 5632),
    ("mlp_down", 1, 5632, 2048),
]


def bench(fn, warmup=10, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1000


print(f"{'layer':<12} {'M':>4} {'K':>6} {'N':>6} | {'FP16':>8} {'dequant+mm':>10} {'int8pack':>10} | {'dq ratio':>8}")
print("-" * 90)

for name, M, K, N in configs:
    x_fp16 = torch.randn(M, K, dtype=torch.float16, device=device)
    w_fp16 = torch.randn(N, K, dtype=torch.float16, device=device)

    # Quantize weight
    scale = w_fp16.abs().amax(dim=1) / 127.0
    scale = scale.clamp(min=1e-8)
    w_int8 = (w_fp16 / scale.unsqueeze(1)).round().clamp(-128, 127).to(torch.int8)

    # 1) FP16 cuBLAS (baseline)
    t_fp16 = bench(lambda: x_fp16 @ w_fp16.T)

    # 2) Dequant INT8->FP16 + cuBLAS matmul (two separate ops)
    #    Upper bound for W8A16 (dequant not fused, but cuBLAS uses tensor cores)
    def dequant_then_mm():
        w_deq = w_int8.half() * scale.unsqueeze(1)
        return x_fp16 @ w_deq.T
    t_dequant_mm = bench(dequant_then_mm)

    # 3) _weight_int8pack_mm (current approach)
    t_pack = bench(lambda: torch._weight_int8pack_mm(x_fp16, w_int8, scale.half()))

    print(f"{name:<12} {M:>4} {K:>6} {N:>6} | {t_fp16:>7.3f}ms {t_dequant_mm:>9.3f}ms {t_pack:>9.3f}ms | {t_fp16/t_dequant_mm:>7.2f}x")

# Also test with n_beams=33 (speculative decoding batch)
print(f"\n--- With n_beams=33 (speculative decoding) ---")
print(f"{'layer':<12} {'M':>4} {'K':>6} {'N':>6} | {'FP16':>8} {'dequant+mm':>10} {'int8pack':>10} | {'dq ratio':>8}")
print("-" * 90)

for name, _, K, N in configs:
    M = 33
    x_fp16 = torch.randn(M, K, dtype=torch.float16, device=device)
    w_fp16 = torch.randn(N, K, dtype=torch.float16, device=device)

    scale = w_fp16.abs().amax(dim=1) / 127.0
    scale = scale.clamp(min=1e-8)
    w_int8 = (w_fp16 / scale.unsqueeze(1)).round().clamp(-128, 127).to(torch.int8)

    t_fp16 = bench(lambda: x_fp16 @ w_fp16.T)

    def dequant_then_mm():
        w_deq = w_int8.half() * scale.unsqueeze(1)
        return x_fp16 @ w_deq.T
    t_dequant_mm = bench(dequant_then_mm)

    t_pack = bench(lambda: torch._weight_int8pack_mm(x_fp16, w_int8, scale.half()))

    print(f"{name:<12} {M:>4} {K:>6} {N:>6} | {t_fp16:>7.3f}ms {t_dequant_mm:>9.3f}ms {t_pack:>9.3f}ms | {t_fp16/t_dequant_mm:>7.2f}x")

# Test torch._int_mm (W8A8) if available
print(f"\n--- W8A8: torch._int_mm ---")
try:
    M, K, N = 33, 2048, 4096
    x_int8 = torch.randint(-128, 127, (M, K), dtype=torch.int8, device=device)
    w_int8_t = torch.randint(-128, 127, (K, N), dtype=torch.int8, device=device)
    # _int_mm requires (M,K) x (K,N) -> (M,N) in int32
    result = torch._int_mm(x_int8, w_int8_t)
    t_int_mm = bench(lambda: torch._int_mm(x_int8, w_int8_t))
    print(f"torch._int_mm (33x2048 @ 2048x4096): {t_int_mm:.3f}ms")
    print(f"Has NaN: {result.isnan().any().item() if result.is_floating_point() else 'N/A (int32)'}")
except Exception as e:
    print(f"torch._int_mm failed: {e}")
