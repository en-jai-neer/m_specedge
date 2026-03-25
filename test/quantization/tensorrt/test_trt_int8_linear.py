"""Benchmark TensorRT INT8 linear layer vs FP16 cuBLAS on Jetson."""
import torch
import numpy as np
import time
import tensorrt as trt

device = "cuda:0"
torch.manual_seed(42)

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


def build_trt_engine(K, N, use_int8=False):
    """Build a TensorRT engine for a linear layer (matmul + optional INT8)."""
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)  # 256MB

    # Enable FP16
    config.set_flag(trt.BuilderFlag.FP16)

    if use_int8:
        config.set_flag(trt.BuilderFlag.INT8)

    # Input: [M, K] - M is dynamic
    x_input = network.add_input("input", trt.float16, (-1, K))

    # Set dynamic shape profile
    profile = builder.create_optimization_profile()
    profile.set_shape("input", min=(1, K), opt=(1, K), max=(64, K))
    config.add_optimization_profile(profile)

    # Weight: [N, K] as constant (transposed for matmul)
    w_np = np.random.randn(N, K).astype(np.float16)
    w_weights = trt.Weights(w_np)
    w_const = network.add_constant((N, K), w_weights)

    # Transpose weight to [K, N] for matmul
    w_shuffle = network.add_shuffle(w_const.get_output(0))
    w_shuffle.first_transpose = (1, 0)

    # MatMul: [M, K] x [K, N] = [M, N]
    matmul = network.add_matrix_multiply(
        x_input, trt.MatrixOperation.NONE,
        w_shuffle.get_output(0), trt.MatrixOperation.NONE
    )

    output = matmul.get_output(0)
    output.name = "output"
    output.dtype = trt.float16
    network.mark_output(output)

    # Build engine
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("Failed to build TensorRT engine")

    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(serialized)
    return engine, w_np


def run_trt_engine(engine, x_torch):
    """Run TensorRT engine with torch tensors."""
    context = engine.create_execution_context()
    M = x_torch.shape[0]
    K = x_torch.shape[1]

    # Get output shape
    context.set_input_shape("input", (M, K))

    # Get output binding info
    N = engine.get_tensor_shape("output")[1]
    output = torch.zeros(M, N, dtype=torch.float16, device=x_torch.device)

    # Set tensor addresses
    context.set_tensor_address("input", x_torch.data_ptr())
    context.set_tensor_address("output", output.data_ptr())

    stream = torch.cuda.current_stream().cuda_stream
    context.execute_async_v3(stream)
    torch.cuda.synchronize()

    return output, context


def bench(fn, warmup=10, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1000


configs = [
    ("q_proj",   2048, 2048),
    ("mlp_up",   2048, 5632),
    ("mlp_down", 5632, 2048),
]

for M in [1, 33]:
    print(f"\n=== M={M} ===")
    print(f"{'layer':<12} {'K':>6} {'N':>6} | {'FP16 cuBLAS':>12} {'TRT FP16':>10} {'TRT INT8':>10} | {'INT8 speedup':>12}")
    print("-" * 85)

    for name, K, N in configs:
        x = torch.randn(M, K, dtype=torch.float16, device=device)
        w = torch.randn(N, K, dtype=torch.float16, device=device)

        # 1. FP16 cuBLAS baseline
        t_fp16 = bench(lambda: x @ w.T)

        # 2. TRT FP16
        try:
            engine_fp16, _ = build_trt_engine(K, N, use_int8=False)
            ctx_fp16 = engine_fp16.create_execution_context()
            ctx_fp16.set_input_shape("input", (M, K))
            out_fp16 = torch.zeros(M, N, dtype=torch.float16, device=device)
            ctx_fp16.set_tensor_address("input", x.data_ptr())
            ctx_fp16.set_tensor_address("output", out_fp16.data_ptr())
            stream = torch.cuda.current_stream().cuda_stream

            def run_trt_fp16():
                ctx_fp16.execute_async_v3(stream)

            t_trt_fp16 = bench(run_trt_fp16)
        except Exception as e:
            t_trt_fp16 = -1
            print(f"  TRT FP16 failed: {e}")

        # 3. TRT INT8
        try:
            engine_int8, _ = build_trt_engine(K, N, use_int8=True)
            ctx_int8 = engine_int8.create_execution_context()
            ctx_int8.set_input_shape("input", (M, K))
            out_int8 = torch.zeros(M, N, dtype=torch.float16, device=device)
            ctx_int8.set_tensor_address("input", x.data_ptr())
            ctx_int8.set_tensor_address("output", out_int8.data_ptr())

            def run_trt_int8():
                ctx_int8.execute_async_v3(stream)

            t_trt_int8 = bench(run_trt_int8)
        except Exception as e:
            t_trt_int8 = -1
            print(f"  TRT INT8 failed: {e}")

        speedup = t_fp16 / t_trt_int8 if t_trt_int8 > 0 else 0
        trt_fp16_str = f"{t_trt_fp16:.3f}ms" if t_trt_fp16 > 0 else "FAILED"
        trt_int8_str = f"{t_trt_int8:.3f}ms" if t_trt_int8 > 0 else "FAILED"
        print(f"{name:<12} {K:>6} {N:>6} | {t_fp16:>10.3f}ms {trt_fp16_str:>10} {trt_int8_str:>10} | {speedup:>10.2f}x")

print("\nDone.")
