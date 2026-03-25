"""Quick test: fused MLP with FP16-only vs INT8 (isolated builds)."""
import torch
import numpy as np
import tensorrt as trt

device = "cuda:0"
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

hidden, intermediate = 2048, 5632
gate_w = np.random.randn(intermediate, hidden).astype(np.float16)
up_w = np.random.randn(intermediate, hidden).astype(np.float16)
down_w = np.random.randn(hidden, intermediate).astype(np.float16)


class Cal(trt.IInt8EntropyCalibrator2):
    def __init__(self):
        super().__init__()
        self._n = 20
        self._cur = 0
        self._buf = torch.randn(1, hidden, dtype=torch.float16, device=device)
        self._cache = None
    def get_batch_size(self): return 1
    def get_batch(self, names):
        if self._cur >= self._n: return None
        self._cur += 1
        self._buf.normal_()
        return [self._buf.data_ptr()]
    def read_calibration_cache(self): return self._cache
    def write_calibration_cache(self, cache): self._cache = cache


def build_fused_mlp(use_int8=False, label=""):
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)
    config.set_flag(trt.BuilderFlag.FP16)

    if use_int8:
        config.set_flag(trt.BuilderFlag.INT8)
        config.int8_calibrator = Cal()

    x_in = network.add_input("input", trt.float16, (-1, hidden))
    profile = builder.create_optimization_profile()
    profile.set_shape("input", (1, hidden), (1, hidden), (64, hidden))
    config.add_optimization_profile(profile)

    # gate_proj
    gc = network.add_constant((intermediate, hidden), trt.Weights(gate_w))
    gt = network.add_shuffle(gc.get_output(0))
    gt.first_transpose = (1, 0)
    gmm = network.add_matrix_multiply(x_in, trt.MatrixOperation.NONE, gt.get_output(0), trt.MatrixOperation.NONE)

    # SiLU
    sig = network.add_activation(gmm.get_output(0), trt.ActivationType.SIGMOID)
    silu = network.add_elementwise(gmm.get_output(0), sig.get_output(0), trt.ElementWiseOperation.PROD)

    # up_proj
    uc = network.add_constant((intermediate, hidden), trt.Weights(up_w))
    ut = network.add_shuffle(uc.get_output(0))
    ut.first_transpose = (1, 0)
    umm = network.add_matrix_multiply(x_in, trt.MatrixOperation.NONE, ut.get_output(0), trt.MatrixOperation.NONE)

    # silu * up
    mul = network.add_elementwise(silu.get_output(0), umm.get_output(0), trt.ElementWiseOperation.PROD)

    # down_proj
    dc = network.add_constant((hidden, intermediate), trt.Weights(down_w))
    dt = network.add_shuffle(dc.get_output(0))
    dt.first_transpose = (1, 0)
    dmm = network.add_matrix_multiply(mul.get_output(0), trt.MatrixOperation.NONE, dt.get_output(0), trt.MatrixOperation.NONE)

    out = dmm.get_output(0)
    out.name = "output"
    out.dtype = trt.float16
    network.mark_output(out)

    print(f"  Building {label}...", end=" ", flush=True)
    serialized = builder.build_serialized_network(network, config)
    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(serialized)
    print("OK")
    return engine


def run_engine(engine, label):
    x = torch.randn(1, hidden, dtype=torch.float16, device=device)
    ctx = engine.create_execution_context()
    stream = torch.cuda.Stream(device=device)
    output = torch.empty(1, hidden, dtype=torch.float16, device=device)
    ctx.set_input_shape("input", (1, hidden))
    ctx.set_tensor_address("input", x.data_ptr())
    ctx.set_tensor_address("output", output.data_ptr())
    ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    print(f"  {label}: output[:5] = {output[0, :5]}")
    print(f"  {label}: all_zero = {(output == 0).all().item()}")


print("=== Test 1: FP16-only fused MLP ===")
e1 = build_fused_mlp(use_int8=False, label="FP16")
run_engine(e1, "FP16")

print("\n=== Test 2: INT8 fused MLP (isolated, first build) ===")
e2 = build_fused_mlp(use_int8=True, label="INT8")
run_engine(e2, "INT8")

print("\n=== Test 3: INT8 single matmul for comparison ===")
K, N = 2048, 5632
w_np = np.random.randn(N, K).astype(np.float16)

builder = trt.Builder(TRT_LOGGER)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)
config.set_flag(trt.BuilderFlag.FP16)
config.set_flag(trt.BuilderFlag.INT8)
config.int8_calibrator = Cal()

x_in = network.add_input("input", trt.float16, (-1, K))
profile = builder.create_optimization_profile()
profile.set_shape("input", (1, K), (1, K), (64, K))
config.add_optimization_profile(profile)

w_const = network.add_constant((N, K), trt.Weights(w_np))
w_t = network.add_shuffle(w_const.get_output(0))
w_t.first_transpose = (1, 0)
mm = network.add_matrix_multiply(x_in, trt.MatrixOperation.NONE, w_t.get_output(0), trt.MatrixOperation.NONE)

out = mm.get_output(0)
out.name = "output"
out.dtype = trt.float16
network.mark_output(out)

print("  Building INT8 single matmul...", end=" ", flush=True)
serialized = builder.build_serialized_network(network, config)
runtime = trt.Runtime(TRT_LOGGER)
e3 = runtime.deserialize_cuda_engine(serialized)
print("OK")
run_engine(e3, "INT8 single matmul")
