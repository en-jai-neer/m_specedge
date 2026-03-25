"""Benchmark fused TRT MLP block: FP16 vs W8A8 vs W8A16 on Jetson."""
import sys
sys.path.insert(0, "src")

import time
import numpy as np
import torch
import tensorrt as trt

device = "cuda:0"
torch.manual_seed(42)

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


class _Calibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, K, device, n_batches=20):
        super().__init__()
        self._n_batches = n_batches
        self._current = 0
        self._d_input = torch.randn(1, K, dtype=torch.float16, device=device)
        self._cache = None

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        if self._current >= self._n_batches:
            return None
        self._current += 1
        self._d_input.normal_()
        return [self._d_input.data_ptr()]

    def read_calibration_cache(self):
        return self._cache

    def write_calibration_cache(self, cache):
        self._cache = cache


def _add_qdq_weight(network, w_fp16_const, name):
    """Add Quantize-Dequantize nodes on weight for W8A16.

    QDQ tells TRT to store weight as INT8 but keep activation and compute in FP16.
    """
    w_out = w_fp16_const.get_output(0)
    shape = w_out.shape  # (out_features, in_features)
    out_features = shape[0]

    # Per-channel scale: max(abs(w)) / 127 per output channel
    w_np = np.array(w_fp16_const.weights, dtype=np.float16).reshape(shape)
    scale_np = np.abs(w_np).max(axis=1).astype(np.float32) / 127.0
    scale_np = np.maximum(scale_np, 1e-8)

    # Scale tensor [out_features]
    scale_const = network.add_constant((out_features,), trt.Weights(scale_np))

    # Quantize: FP16 -> INT8
    q_layer = network.add_quantize(w_out, scale_const.get_output(0))
    q_layer.axis = 0
    q_layer.name = f"{name}_quantize"

    # Dequantize: INT8 -> FP16
    dq_layer = network.add_dequantize(q_layer.get_output(0), scale_const.get_output(0))
    dq_layer.axis = 0
    dq_layer.name = f"{name}_dequantize"

    return dq_layer.get_output(0)


def build_fused_mlp_engine(gate_w, up_w, down_w, hidden, intermediate, method, max_batch):
    """Build a single TRT engine for: down(silu(gate(x)) * up(x))"""
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)

    config.set_flag(trt.BuilderFlag.FP16)

    if method == "w8a8":
        config.set_flag(trt.BuilderFlag.INT8)
        calibrator = _Calibrator(hidden, device, n_batches=20)
        config.int8_calibrator = calibrator

    # Input: [M, hidden]
    x_input = network.add_input("input", trt.float16, (-1, hidden))

    profile = builder.create_optimization_profile()
    profile.set_shape("input", min=(1, hidden), opt=(1, hidden), max=(max_batch, hidden))
    config.add_optimization_profile(profile)

    # gate_proj weight constant [intermediate, hidden]
    gate_const = network.add_constant((intermediate, hidden), trt.Weights(gate_w))
    if method == "w8a16":
        gate_out = _add_qdq_weight(network, gate_const, "gate")
    else:
        gate_out = gate_const.get_output(0)
    gate_t = network.add_shuffle(gate_out)
    gate_t.first_transpose = (1, 0)
    gate_mm = network.add_matrix_multiply(
        x_input, trt.MatrixOperation.NONE,
        gate_t.get_output(0), trt.MatrixOperation.NONE,
    )

    # SiLU(x) = x * sigmoid(x)
    sigmoid = network.add_activation(
        gate_mm.get_output(0), trt.ActivationType.SIGMOID
    )
    silu = network.add_elementwise(
        gate_mm.get_output(0), sigmoid.get_output(0),
        trt.ElementWiseOperation.PROD,
    )

    # up_proj weight constant [intermediate, hidden]
    up_const = network.add_constant((intermediate, hidden), trt.Weights(up_w))
    if method == "w8a16":
        up_out = _add_qdq_weight(network, up_const, "up")
    else:
        up_out = up_const.get_output(0)
    up_t = network.add_shuffle(up_out)
    up_t.first_transpose = (1, 0)
    up_mm = network.add_matrix_multiply(
        x_input, trt.MatrixOperation.NONE,
        up_t.get_output(0), trt.MatrixOperation.NONE,
    )

    # silu(gate(x)) * up(x)
    mul = network.add_elementwise(
        silu.get_output(0), up_mm.get_output(0),
        trt.ElementWiseOperation.PROD,
    )

    # down_proj weight constant [hidden, intermediate]
    down_const = network.add_constant((hidden, intermediate), trt.Weights(down_w))
    if method == "w8a16":
        down_out = _add_qdq_weight(network, down_const, "down")
    else:
        down_out = down_const.get_output(0)
    down_t = network.add_shuffle(down_out)
    down_t.first_transpose = (1, 0)
    down_mm = network.add_matrix_multiply(
        mul.get_output(0), trt.MatrixOperation.NONE,
        down_t.get_output(0), trt.MatrixOperation.NONE,
    )

    out = down_mm.get_output(0)
    out.name = "output"
    out.dtype = trt.float16
    network.mark_output(out)

    print(f"  Building {method} engine...", end=" ", flush=True)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"Failed to build {method} MLP engine")

    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(serialized)
    print("OK")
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


def run_trt_test(engine, x, out_fp16, method_name):
    M = x.shape[0]
    hidden = x.shape[1]
    ctx = engine.create_execution_context()
    stream = torch.cuda.current_stream().cuda_stream

    output = torch.empty(M, hidden, dtype=torch.float16, device=device)
    ctx.set_input_shape("input", (M, hidden))
    ctx.set_tensor_address("input", x.data_ptr())
    ctx.set_tensor_address("output", output.data_ptr())

    def run():
        ctx.execute_async_v3(stream)

    t = bench(run)

    # Get correctness
    run()
    torch.cuda.synchronize()

    cos = torch.nn.functional.cosine_similarity(
        out_fp16.float().flatten(), output.float().flatten(), dim=0
    ).item()

    print(f"  {method_name}: {t:.3f} ms  (cosine sim: {cos:.6f})")
    return t, cos


# Qwen3-1.7B MLP dimensions
hidden = 2048
intermediate = 5632

from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP, Qwen3Config

qwen_config = Qwen3Config(
    hidden_size=hidden,
    intermediate_size=intermediate,
    hidden_act="silu",
)
mlp = Qwen3MLP(qwen_config).half().to(device).eval()

gate_w = mlp.gate_proj.weight.data.cpu().to(torch.float16).numpy()
up_w = mlp.up_proj.weight.data.cpu().to(torch.float16).numpy()
down_w = mlp.down_proj.weight.data.cpu().to(torch.float16).numpy()

max_batch = 64

for M in [1, 33]:
    print(f"\n{'='*50}")
    print(f"M={M}")
    print(f"{'='*50}")
    x = torch.randn(M, hidden, dtype=torch.float16, device=device)

    with torch.no_grad():
        out_fp16 = mlp(x)
    t_fp16 = bench(lambda: mlp(x))
    print(f"  FP16:   {t_fp16:.3f} ms")

    # W8A8
    print("Building W8A8...")
    engine_w8a8 = build_fused_mlp_engine(
        gate_w, up_w, down_w, hidden, intermediate, "w8a8", max_batch
    )
    t_w8a8, cos_w8a8 = run_trt_test(engine_w8a8, x, out_fp16, "W8A8")

    # W8A16
    print("Building W8A16...")
    engine_w8a16 = build_fused_mlp_engine(
        gate_w, up_w, down_w, hidden, intermediate, "w8a16", max_batch
    )
    t_w8a16, cos_w8a16 = run_trt_test(engine_w8a16, x, out_fp16, "W8A16")

    print(f"\n  Summary (M={M}):")
    print(f"  {'Method':<10} {'Time':>8} {'Speedup':>8} {'Cosine':>8}")
    print(f"  {'-'*36}")
    print(f"  {'FP16':<10} {t_fp16:>7.3f}ms {'1.00x':>8} {'1.000':>8}")
    print(f"  {'W8A8':<10} {t_w8a8:>7.3f}ms {t_fp16/t_w8a8:>7.2f}x {cos_w8a8:>8.4f}")
    print(f"  {'W8A16':<10} {t_w8a16:>7.3f}ms {t_fp16/t_w8a16:>7.2f}x {cos_w8a16:>8.4f}")

print("\nDone.")
