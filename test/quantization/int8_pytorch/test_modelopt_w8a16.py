"""Test ModelOpt W8A16 quantization on Jetson."""
import torch
import time

device = "cuda:0"
torch.manual_seed(42)

# 1. Check ModelOpt is importable
print("=== ModelOpt W8A16 Test ===")
try:
    import modelopt.torch.quantization as mtq
    print(f"ModelOpt imported successfully")
except ImportError as e:
    print(f"ModelOpt import failed: {e}")
    exit(1)

# 2. Check available quantization configs
print(f"\nAvailable configs:")
for attr in dir(mtq):
    if "INT8" in attr or "W8" in attr or "WEIGHT" in attr:
        print(f"  mtq.{attr}")

# 3. Simple benchmark: FP16 vs ModelOpt INT8 on a single Linear layer
K, N = 2048, 5632  # Qwen3-1.7B mlp_up dimensions
M = 1

print(f"\n=== Linear layer benchmark (M={M}, K={K}, N={N}) ===")

# FP16 baseline
linear_fp16 = torch.nn.Linear(K, N, bias=False).half().to(device)
x = torch.randn(M, K, dtype=torch.float16, device=device)


def bench(fn, warmup=10, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1000


t_fp16 = bench(lambda: linear_fp16(x))
print(f"FP16:        {t_fp16:.3f} ms")

# ModelOpt W8A16 quantization
linear_int8 = torch.nn.Linear(K, N, bias=False).half().to(device)

# Try weight-only INT8 config
try:
    # Calibration forward loop
    def forward_loop(model):
        for _ in range(10):
            model(x)

    mtq.quantize(linear_int8, mtq.INT8_DEFAULT_CFG, forward_loop=forward_loop)
    print(f"Quantization applied successfully")
    print(f"Quantized module type: {type(linear_int8)}")

    t_int8 = bench(lambda: linear_int8(x))
    print(f"ModelOpt INT8: {t_int8:.3f} ms")
    print(f"Speedup: {t_fp16 / t_int8:.2f}x")

    # Correctness check
    with torch.no_grad():
        out_fp16 = linear_fp16(x)
        # Copy weights to compare
        linear_int8_check = torch.nn.Linear(K, N, bias=False).half().to(device)
        linear_int8_check.weight.data.copy_(linear_fp16.weight.data)
        mtq.quantize(linear_int8_check, mtq.INT8_DEFAULT_CFG, forward_loop=forward_loop)
        out_int8 = linear_int8_check(x)

        cos_sim = torch.nn.functional.cosine_similarity(
            out_fp16.float().flatten(), out_int8.float().flatten(), dim=0
        ).item()
        print(f"\nCosine similarity: {cos_sim:.6f}")

except Exception as e:
    print(f"ModelOpt quantization failed: {e}")
    import traceback
    traceback.print_exc()

# 4. Try on a small transformer-like model
print(f"\n=== Small MLP block test ===")
try:
    class SimpleMLP(torch.nn.Module):
        def __init__(self, hidden=2048, intermediate=5632):
            super().__init__()
            self.up = torch.nn.Linear(hidden, intermediate, bias=False)
            self.down = torch.nn.Linear(intermediate, hidden, bias=False)
            self.act = torch.nn.SiLU()

        def forward(self, x):
            return self.down(self.act(self.up(x)))

    mlp_fp16 = SimpleMLP().half().to(device)
    mlp_int8 = SimpleMLP().half().to(device)
    mlp_int8.load_state_dict(mlp_fp16.state_dict())

    x_mlp = torch.randn(1, 2048, dtype=torch.float16, device=device)

    t_mlp_fp16 = bench(lambda: mlp_fp16(x_mlp))

    def mlp_forward_loop(model):
        for _ in range(10):
            model(x_mlp)

    mtq.quantize(mlp_int8, mtq.INT8_DEFAULT_CFG, forward_loop=mlp_forward_loop)
    t_mlp_int8 = bench(lambda: mlp_int8(x_mlp))

    print(f"MLP FP16:        {t_mlp_fp16:.3f} ms")
    print(f"MLP ModelOpt INT8: {t_mlp_int8:.3f} ms")
    print(f"MLP Speedup: {t_mlp_fp16 / t_mlp_int8:.2f}x")

except Exception as e:
    print(f"MLP test failed: {e}")
    import traceback
    traceback.print_exc()
