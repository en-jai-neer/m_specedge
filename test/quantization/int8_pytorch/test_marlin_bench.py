"""Benchmark Marlin W4A16 kernel on Jetson."""
import torch
import time
import marlin

print("Marlin imported successfully")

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


# Marlin requires: K % 128 == 0, N % 256 == 0
# Qwen3-1.7B hidden=2048, intermediate=5632 -> round to 5632 (not divisible by 256)
# Use closest valid sizes
configs = [
    ("q_proj",   2048, 2048),
    ("mlp_up",   2048, 5632),   # 5632 % 256 = 0 ✓
    ("mlp_down", 5632, 2048),
]

for Ms in [1, 33]:
    print(f"\n--- M={Ms} ---")
    print(f"{'layer':<12} {'K':>6} {'N':>6} | {'FP16':>8} {'Marlin':>8} | {'speedup':>8}")
    print("-" * 65)

    for name, K, N in configs:
        x = torch.randn(Ms, K, dtype=torch.float16, device=device)
        w_fp16 = torch.randn(K, N, dtype=torch.float16, device=device)

        # FP16 baseline
        t_fp16 = bench(lambda: x @ w_fp16)

        try:
            # Create Marlin layer and pack weights
            layer = marlin.Layer(K, N, groupsize=-1)

            # Create a fake linear layer for packing
            linear = torch.nn.Linear(K, N, bias=False).half().to(device)
            # Simulate fake-quantized weights
            scale = linear.weight.data.abs().amax(dim=1, keepdim=True) / 7.0  # 4-bit range
            linear.weight.data = (linear.weight.data / scale).round().clamp(-8, 7) * scale
            scales = torch.ones(1, N, dtype=torch.float16, device=device)

            layer.pack(linear, scales)

            # Benchmark using layer.forward
            t_marlin = bench(lambda: layer(x))
            speedup = t_fp16 / t_marlin
            print(f"{name:<12} {K:>6} {N:>6} | {t_fp16:>7.3f}ms {t_marlin:>7.3f}ms | {speedup:>7.2f}x")
        except Exception as e:
            print(f"{name:<12} {K:>6} {N:>6} | {t_fp16:>7.3f}ms  FAILED   | {e}")
