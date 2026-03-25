"""
Test optimized W8A8 paths on Jetson:
1. torch.compile fusion of quantize+matmul+dequant
2. Static activation scale (no per-token dynamic)
3. torchao 0.16.0 API
4. Pre-quantized activation caching
"""

import torch
import time

print(f"PyTorch: {torch.__version__}")
print(f"Device: {torch.cuda.get_device_name(0)}")

K, N = 2048, 5632  # gate_proj
PAD_M = 17  # minimum for _int_mm


def bench(fn, n=200, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


# Setup
w_fp16 = torch.randn(N, K, dtype=torch.float16, device="cuda")
w_scale = w_fp16.abs().amax(dim=1, keepdim=True) / 127.0
w_int8 = (w_fp16 / w_scale).round().clamp(-128, 127).to(torch.int8)

for M_actual in [1, 33]:
    M = max(M_actual, PAD_M)
    x = torch.randn(M, K, dtype=torch.float16, device="cuda")

    print(f"\n{'='*60}")
    print(f"M={M_actual} (padded to {M})")
    print(f"{'='*60}")

    # Baseline FP16
    fp16_ms = bench(lambda: torch.mm(x, w_fp16.t()))
    print(f"  FP16 mm:                    {fp16_ms:.3f}ms")

    # Raw _int_mm (pre-quantized, no overhead)
    x_scale = x.abs().amax(dim=1, keepdim=True) / 127.0
    x_int8 = (x / x_scale).round().clamp(-128, 127).to(torch.int8)
    raw_ms = bench(lambda: torch._int_mm(x_int8, w_int8.t()))
    print(f"  _int_mm (pre-quantized):    {raw_ms:.3f}ms  ({fp16_ms/raw_ms:.2f}x)")

    # ---- Optimization 1: torch.compile ----
    print()

    def dynamic_w8a8(x, w_int8, w_scale):
        x_scale = x.abs().amax(dim=1, keepdim=True) / 127.0
        x_int8 = (x / x_scale).round().clamp(-128, 127).to(torch.int8)
        out = torch._int_mm(x_int8, w_int8.t())
        return out.to(torch.float16) * (x_scale * w_scale.t())

    naive_ms = bench(lambda: dynamic_w8a8(x, w_int8, w_scale))
    print(f"  Dynamic W8A8 (naive):       {naive_ms:.3f}ms  ({fp16_ms/naive_ms:.2f}x)")

    try:
        compiled_fn = torch.compile(dynamic_w8a8, mode="max-autotune")
        # Warmup compile
        for _ in range(3):
            compiled_fn(x, w_int8, w_scale)
        torch.cuda.synchronize()
        compiled_ms = bench(lambda: compiled_fn(x, w_int8, w_scale))
        print(f"  Dynamic W8A8 (compiled):    {compiled_ms:.3f}ms  ({fp16_ms/compiled_ms:.2f}x)")
    except Exception as e:
        print(f"  Dynamic W8A8 (compiled):    FAILED ({e})")

    # ---- Optimization 2: Static activation scale ----
    print()

    # Pre-compute a fixed scale (e.g., from calibration)
    static_x_scale = torch.tensor([[0.5]], dtype=torch.float16, device="cuda")
    inv_static_x_scale = 127.0 / static_x_scale

    def static_w8a8(x, w_int8, w_scale, inv_scale, scale):
        x_int8 = (x * inv_scale).round().clamp(-128, 127).to(torch.int8)
        out = torch._int_mm(x_int8, w_int8.t())
        return out.to(torch.float16) * (scale * w_scale.t())

    static_ms = bench(lambda: static_w8a8(x, w_int8, w_scale, inv_static_x_scale, static_x_scale))
    print(f"  Static W8A8 (no amax):      {static_ms:.3f}ms  ({fp16_ms/static_ms:.2f}x)")

    try:
        compiled_static = torch.compile(static_w8a8, mode="max-autotune")
        for _ in range(3):
            compiled_static(x, w_int8, w_scale, inv_static_x_scale, static_x_scale)
        torch.cuda.synchronize()
        compiled_static_ms = bench(lambda: compiled_static(x, w_int8, w_scale, inv_static_x_scale, static_x_scale))
        print(f"  Static W8A8 (compiled):     {compiled_static_ms:.3f}ms  ({fp16_ms/compiled_static_ms:.2f}x)")
    except Exception as e:
        print(f"  Static W8A8 (compiled):     FAILED ({e})")

    # ---- Optimization 3: Minimal quantize (vectorized) ----
    print()

    def minimal_w8a8(x, w_int8, w_scale):
        # Single pass: multiply by fixed scale and cast
        x_int8 = x.mul(254.0).round().to(torch.int8)  # approximate, no clamping
        out = torch._int_mm(x_int8, w_int8.t())
        return out.to(torch.float16) * (w_scale.t() / 254.0)

    try:
        minimal_ms = bench(lambda: minimal_w8a8(x, w_int8, w_scale))
        print(f"  Minimal W8A8 (approx):      {minimal_ms:.3f}ms  ({fp16_ms/minimal_ms:.2f}x)")
    except Exception as e:
        print(f"  Minimal W8A8 (approx):      FAILED ({e})")


# ---- Part 2: torchao 0.16 API ----
print(f"\n{'='*60}")
print("torchao 0.16.0 API check")
print(f"{'='*60}")

try:
    import torchao
    print(f"torchao: {torchao.__version__}")

    # List available quantization functions
    from torchao import quantization
    available = [x for x in dir(quantization) if "int8" in x.lower() or "quant" in x.lower()]
    print(f"Available int8/quant APIs: {available}")

    # Try different import paths
    for name in [
        "int8_weight_only",
        "Int8WeightOnlyConfig",
        "int8_dynamic_activation_int8_weight",
        "Int8DynActInt8WeightConfig",
        "Int8DynamicActivationInt8WeightConfig",
    ]:
        try:
            obj = getattr(quantization, name)
            print(f"  {name}: OK ({type(obj).__name__})")
        except AttributeError:
            print(f"  {name}: NOT FOUND")

except Exception as e:
    print(f"  torchao failed: {e}")
