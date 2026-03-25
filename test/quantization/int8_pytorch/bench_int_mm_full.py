"""
Benchmark _int_mm (W8A8) on Jetson for all Qwen3-1.7B layer sizes.
Tests M=1 (padded to 17), M=33 (speculative batch).
Also tests torchao quantization and end-to-end model inference.
"""

import torch
import time

print(f"PyTorch: {torch.__version__}")
print(f"Device: {torch.cuda.get_device_name(0)}")
print()

# Qwen3-1.7B layer dimensions
LAYERS = {
    "q_proj":   (2048, 2048),
    "k_proj":   (2048, 256),
    "v_proj":   (2048, 256),
    "o_proj":   (2048, 2048),
    "gate_proj": (2048, 5632),
    "up_proj":  (2048, 5632),
    "down_proj": (5632, 2048),
}


def bench_mm(x, w, n=200, warmup=10):
    for _ in range(warmup):
        torch.mm(x, w)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        torch.mm(x, w)
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


def bench_int_mm(x_int8, w_int8, n=200, warmup=10):
    for _ in range(warmup):
        torch._int_mm(x_int8, w_int8.t())
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        torch._int_mm(x_int8, w_int8.t())
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


# ============================
# Part 1: Per-layer benchmark
# ============================
print("=" * 70)
print("Part 1: Per-layer _int_mm vs FP16 benchmark")
print("=" * 70)

for M_actual in [1, 33]:
    # _int_mm requires M >= 16
    M_padded = max(M_actual, 17)
    print(f"\n--- M={M_actual} (padded to {M_padded}) ---")
    print(f"{'Layer':<12} {'K':>6} {'N':>6} {'FP16 (ms)':>10} {'INT8 (ms)':>10} {'Speedup':>8} {'Cosine':>8}")

    total_fp16 = 0
    total_int8 = 0

    for name, (K, N) in LAYERS.items():
        # FP16
        w_fp16 = torch.randn(N, K, dtype=torch.float16, device="cuda")
        x_fp16 = torch.randn(M_padded, K, dtype=torch.float16, device="cuda")
        fp16_ms = bench_mm(x_fp16, w_fp16.t())

        # INT8 quantize
        w_scale = w_fp16.abs().amax(dim=1, keepdim=True) / 127.0
        w_int8 = (w_fp16 / w_scale).round().clamp(-128, 127).to(torch.int8)

        x_scale = x_fp16.abs().amax(dim=1, keepdim=True) / 127.0
        x_int8 = (x_fp16 / x_scale).round().clamp(-128, 127).to(torch.int8)

        int8_ms = bench_int_mm(x_int8, w_int8)

        # Correctness check
        fp16_out = torch.mm(x_fp16, w_fp16.t())
        int8_out = torch._int_mm(x_int8, w_int8.t()).float() * (x_scale * w_scale.t())
        cosine = torch.nn.functional.cosine_similarity(
            fp16_out[:M_actual].flatten().float(),
            int8_out[:M_actual].flatten().float(),
            dim=0,
        ).item()

        speedup = fp16_ms / int8_ms
        total_fp16 += fp16_ms
        total_int8 += int8_ms

        print(f"{name:<12} {K:>6} {N:>6} {fp16_ms:>10.3f} {int8_ms:>10.3f} {speedup:>7.2f}x {cosine:>8.4f}")

    print(f"{'TOTAL':<12} {'':>6} {'':>6} {total_fp16:>10.3f} {total_int8:>10.3f} {total_fp16/total_int8:>7.2f}x")


# ============================
# Part 2: Overhead of dequant
# ============================
print("\n" + "=" * 70)
print("Part 2: Full W8A8 pipeline (quantize_act + _int_mm + dequant)")
print("=" * 70)

for M_actual in [1, 33]:
    M_padded = max(M_actual, 17)
    print(f"\n--- M={M_actual} (padded to {M_padded}) ---")

    K, N = 2048, 5632  # gate_proj as example
    w_fp16 = torch.randn(N, K, dtype=torch.float16, device="cuda")
    x_fp16 = torch.randn(M_padded, K, dtype=torch.float16, device="cuda")

    w_scale = w_fp16.abs().amax(dim=1, keepdim=True) / 127.0
    w_int8 = (w_fp16 / w_scale).round().clamp(-128, 127).to(torch.int8)

    def full_int8_forward(x, w_int8, w_scale):
        # Dynamic activation quantization
        x_scale = x.abs().amax(dim=1, keepdim=True) / 127.0
        x_int8 = (x / x_scale).round().clamp(-128, 127).to(torch.int8)
        # INT8 matmul
        out_int32 = torch._int_mm(x_int8, w_int8.t())
        # Dequantize
        return out_int32.to(torch.float16) * (x_scale * w_scale.t())

    # Warmup
    for _ in range(10):
        full_int8_forward(x_fp16, w_int8, w_scale)
    torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(200):
        full_int8_forward(x_fp16, w_int8, w_scale)
    torch.cuda.synchronize()
    full_ms = (time.time() - t0) / 200 * 1000

    fp16_ms = bench_mm(x_fp16, w_fp16.t())

    print(f"  FP16 mm:           {fp16_ms:.3f}ms")
    print(f"  Full INT8 pipeline: {full_ms:.3f}ms")
    print(f"  Speedup:            {fp16_ms/full_ms:.2f}x")


# ============================
# Part 3: torchao check
# ============================
print("\n" + "=" * 70)
print("Part 3: torchao int8 quantization")
print("=" * 70)

try:
    import torchao
    print(f"torchao version: {torchao.__version__}")

    from torchao.quantization import (
        quantize_,
        int8_weight_only,
        int8_dynamic_activation_int8_weight,
    )

    import torch.nn as nn

    # Test on a simple linear
    linear = nn.Linear(2048, 5632, bias=False, dtype=torch.float16, device="cuda")

    x_test = torch.randn(17, 2048, dtype=torch.float16, device="cuda")

    # Baseline
    for _ in range(5):
        linear(x_test)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(100):
        linear(x_test)
    torch.cuda.synchronize()
    fp16_ms = (time.time() - t0) / 100 * 1000
    print(f"  FP16 linear: {fp16_ms:.3f}ms")

    # W8A8 dynamic
    linear_w8a8 = nn.Linear(2048, 5632, bias=False, dtype=torch.float16, device="cuda")
    linear_w8a8.load_state_dict(linear.state_dict())
    try:
        quantize_(linear_w8a8, int8_dynamic_activation_int8_weight())
        for _ in range(5):
            linear_w8a8(x_test)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(100):
            linear_w8a8(x_test)
        torch.cuda.synchronize()
        w8a8_ms = (time.time() - t0) / 100 * 1000
        print(f"  torchao W8A8: {w8a8_ms:.3f}ms (speedup: {fp16_ms/w8a8_ms:.2f}x)")
    except Exception as e:
        print(f"  torchao W8A8: FAILED ({e})")

    # W8A16
    linear_w8 = nn.Linear(2048, 5632, bias=False, dtype=torch.float16, device="cuda")
    linear_w8.load_state_dict(linear.state_dict())
    try:
        quantize_(linear_w8, int8_weight_only())
        for _ in range(5):
            linear_w8(x_test)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(100):
            linear_w8(x_test)
        torch.cuda.synchronize()
        w8_ms = (time.time() - t0) / 100 * 1000
        print(f"  torchao W8A16: {w8_ms:.3f}ms (speedup: {fp16_ms/w8_ms:.2f}x)")
    except Exception as e:
        print(f"  torchao W8A16: FAILED ({e})")

except Exception as e:
    print(f"  torchao test failed: {e}")
    import traceback
    traceback.print_exc()
