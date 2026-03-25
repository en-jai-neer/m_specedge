import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.version.cuda}")
print(f"Device: {torch.cuda.get_device_name(0)}")
print(f"Arch: {torch.cuda.get_device_capability(0)}")
print()

# Check available quantization backends
checks = {
    "torch._weight_int8pack_mm": lambda: hasattr(torch, "_weight_int8pack_mm"),
    "torch._int_mm": lambda: hasattr(torch, "_int_mm"),
    "torch.compile": lambda: hasattr(torch, "compile"),
    "torchao": lambda: __import__("torchao") and True,
    "bitsandbytes": lambda: __import__("bitsandbytes") and True,
    "awq (autoawq)": lambda: __import__("awq") and True,
    "quanto": lambda: __import__("quanto") and True,
    "onnxruntime": lambda: __import__("onnxruntime") and True,
    "tensorrt": lambda: __import__("tensorrt") and True,
}

print("=== Available backends ===")
for name, check in checks.items():
    try:
        ok = check()
        print(f"  {name}: {'OK' if ok else 'NO'}")
    except Exception as e:
        print(f"  {name}: NO ({type(e).__name__})")

# Quick benchmark: FP16 vs existing Int8Linear
print("\n=== Quick FP16 vs Int8 benchmark (single linear) ===")
M, K, N = 1, 2048, 2048

# FP16
w_fp16 = torch.randn(N, K, dtype=torch.float16, device="cuda")
x = torch.randn(M, K, dtype=torch.float16, device="cuda")

for _ in range(5):
    torch.mm(x, w_fp16.t())
torch.cuda.synchronize()

import time
t0 = time.time()
for _ in range(100):
    torch.mm(x, w_fp16.t())
torch.cuda.synchronize()
fp16_ms = (time.time() - t0) / 100 * 1000
print(f"  FP16 mm: {fp16_ms:.3f}ms")

# Int8 pack mm (if available)
if hasattr(torch, "_weight_int8pack_mm"):
    scale = w_fp16.abs().amax(dim=1) / 127.0
    w_int8 = (w_fp16 / scale.unsqueeze(1)).round().clamp(-128, 127).to(torch.int8)

    for _ in range(5):
        torch._weight_int8pack_mm(x, w_int8, scale)
    torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(100):
        torch._weight_int8pack_mm(x, w_int8, scale)
    torch.cuda.synchronize()
    int8_ms = (time.time() - t0) / 100 * 1000
    print(f"  Int8 pack mm: {int8_ms:.3f}ms")
    print(f"  Speedup: {fp16_ms/int8_ms:.2f}x")

# Int8 _int_mm (W8A8)
if hasattr(torch, "_int_mm"):
    w_int8 = torch.randint(-128, 127, (N, K), dtype=torch.int8, device="cuda")
    # _int_mm needs M >= 16
    x_padded = torch.randint(-128, 127, (max(M, 17), K), dtype=torch.int8, device="cuda")

    try:
        for _ in range(5):
            torch._int_mm(x_padded, w_int8.t())
        torch.cuda.synchronize()

        t0 = time.time()
        for _ in range(100):
            torch._int_mm(x_padded, w_int8.t())
        torch.cuda.synchronize()
        intmm_ms = (time.time() - t0) / 100 * 1000
        print(f"  _int_mm (M={x_padded.shape[0]}): {intmm_ms:.3f}ms")
    except Exception as e:
        print(f"  _int_mm: FAILED ({e})")

# Batch size test (M=33, speculative decoding)
print("\n=== Batch M=33 (speculative decoding) ===")
M = 33
x = torch.randn(M, K, dtype=torch.float16, device="cuda")

for _ in range(5):
    torch.mm(x, w_fp16.t())
torch.cuda.synchronize()

t0 = time.time()
for _ in range(100):
    torch.mm(x, w_fp16.t())
torch.cuda.synchronize()
fp16_ms = (time.time() - t0) / 100 * 1000
print(f"  FP16 mm: {fp16_ms:.3f}ms")

if hasattr(torch, "_weight_int8pack_mm"):
    scale = w_fp16.abs().amax(dim=1) / 127.0
    w_int8 = (w_fp16 / scale.unsqueeze(1)).round().clamp(-128, 127).to(torch.int8)

    for _ in range(5):
        torch._weight_int8pack_mm(x, w_int8, scale)
    torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(100):
        torch._weight_int8pack_mm(x, w_int8, scale)
    torch.cuda.synchronize()
    int8_ms = (time.time() - t0) / 100 * 1000
    print(f"  Int8 pack mm: {int8_ms:.3f}ms")
    print(f"  Speedup: {fp16_ms/int8_ms:.2f}x")
