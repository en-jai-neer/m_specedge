"""TensorRT INT8 linear layer with calibration on Jetson."""
import torch
import numpy as np
import time
import tensorrt as trt

device = "cuda:0"
torch.manual_seed(42)

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


class SimpleCalibrator(trt.IInt8EntropyCalibrator2):
    """Simple INT8 calibrator using random data."""

    def __init__(self, M, K, n_batches=50):
        super().__init__()
        self.M = M
        self.K = K
        self.n_batches = n_batches
        self.current = 0
        # Allocate device memory for calibration input
        self.d_input = torch.randn(M, K, dtype=torch.float16, device="cuda:0")
        self.cache_file = None

    def get_batch_size(self):
        return self.M

    def get_batch(self, names):
        if self.current >= self.n_batches:
            return None
        self.current += 1
        self.d_input.normal_()
        return [self.d_input.data_ptr()]

    def read_calibration_cache(self):
        return self.cache_file

    def write_calibration_cache(self, cache):
        self.cache_file = cache


def build_trt_engine_int8(K, N, M_opt=1):
    """Build TensorRT engine with INT8 + calibration."""
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)

    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.INT8)

    # Set calibrator
    calibrator = SimpleCalibrator(M_opt, K, n_batches=50)
    config.int8_calibrator = calibrator

    # Input
    x_input = network.add_input("input", trt.float16, (-1, K))

    profile = builder.create_optimization_profile()
    profile.set_shape("input", min=(1, K), opt=(M_opt, K), max=(64, K))
    config.add_optimization_profile(profile)

    # Weight constant
    w_np = np.random.randn(N, K).astype(np.float16)
    w_const = network.add_constant((N, K), trt.Weights(w_np))

    # Transpose to [K, N]
    w_t = network.add_shuffle(w_const.get_output(0))
    w_t.first_transpose = (1, 0)

    # MatMul
    matmul = network.add_matrix_multiply(
        x_input, trt.MatrixOperation.NONE,
        w_t.get_output(0), trt.MatrixOperation.NONE
    )

    output = matmul.get_output(0)
    output.name = "output"
    output.dtype = trt.float16
    network.mark_output(output)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("Failed to build INT8 engine")

    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(serialized)
    return engine


def build_trt_engine_fp16(K, N, M_opt=1):
    """Build TensorRT engine with FP16 only."""
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)

    config.set_flag(trt.BuilderFlag.FP16)

    x_input = network.add_input("input", trt.float16, (-1, K))

    profile = builder.create_optimization_profile()
    profile.set_shape("input", min=(1, K), opt=(M_opt, K), max=(64, K))
    config.add_optimization_profile(profile)

    w_np = np.random.randn(N, K).astype(np.float16)
    w_const = network.add_constant((N, K), trt.Weights(w_np))

    w_t = network.add_shuffle(w_const.get_output(0))
    w_t.first_transpose = (1, 0)

    matmul = network.add_matrix_multiply(
        x_input, trt.MatrixOperation.NONE,
        w_t.get_output(0), trt.MatrixOperation.NONE
    )

    output = matmul.get_output(0)
    output.name = "output"
    output.dtype = trt.float16
    network.mark_output(output)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("Failed to build FP16 engine")

    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(serialized)
    return engine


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

stream = torch.cuda.current_stream().cuda_stream

for M in [1, 33]:
    print(f"\n=== M={M} ===")
    print(f"{'layer':<12} {'K':>6} {'N':>6} | {'cuBLAS FP16':>12} {'TRT FP16':>10} {'TRT INT8':>10} | {'INT8 vs FP16':>12}")
    print("-" * 85)

    for name, K, N in configs:
        x = torch.randn(M, K, dtype=torch.float16, device=device)
        w = torch.randn(N, K, dtype=torch.float16, device=device)

        # 1. cuBLAS FP16
        t_cublas = bench(lambda: x @ w.T)

        # 2. TRT FP16
        try:
            engine_fp16 = build_trt_engine_fp16(K, N, M_opt=M)
            ctx_fp16 = engine_fp16.create_execution_context()
            ctx_fp16.set_input_shape("input", (M, K))
            out_fp16 = torch.zeros(M, N, dtype=torch.float16, device=device)
            ctx_fp16.set_tensor_address("input", x.data_ptr())
            ctx_fp16.set_tensor_address("output", out_fp16.data_ptr())

            def run_fp16():
                ctx_fp16.execute_async_v3(stream)

            t_trt_fp16 = bench(run_fp16)
            trt_fp16_str = f"{t_trt_fp16:.3f}ms"
        except Exception as e:
            t_trt_fp16 = -1
            trt_fp16_str = "FAILED"
            print(f"  TRT FP16 failed: {e}")

        # 3. TRT INT8 with calibration
        try:
            print(f"  Building INT8 engine for {name}...", end=" ", flush=True)
            engine_int8 = build_trt_engine_int8(K, N, M_opt=M)
            ctx_int8 = engine_int8.create_execution_context()
            ctx_int8.set_input_shape("input", (M, K))
            out_int8 = torch.zeros(M, N, dtype=torch.float16, device=device)
            ctx_int8.set_tensor_address("input", x.data_ptr())
            ctx_int8.set_tensor_address("output", out_int8.data_ptr())

            def run_int8():
                ctx_int8.execute_async_v3(stream)

            t_trt_int8 = bench(run_int8)
            trt_int8_str = f"{t_trt_int8:.3f}ms"
            print("OK")
        except Exception as e:
            t_trt_int8 = -1
            trt_int8_str = "FAILED"
            print(f"FAILED: {e}")

        speedup = t_cublas / t_trt_int8 if t_trt_int8 > 0 else 0
        print(f"{name:<12} {K:>6} {N:>6} | {t_cublas:>10.3f}ms {trt_fp16_str:>10} {trt_int8_str:>10} | {speedup:>10.2f}x")

print("\nDone.")
