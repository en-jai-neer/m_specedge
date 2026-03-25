"""Minimal test: same build as test_trt_fused_mlp.py but with real Qwen3 weights."""
import sys
sys.path.insert(0, "src")

import time
import numpy as np
import torch
import tensorrt as trt
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP, Qwen3Config

device = "cuda:0"
torch.manual_seed(42)
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

# === Exact same calibrator and build function from test_trt_fused_mlp.py ===

class _Calibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, K, device, n_batches=20):
        super().__init__()
        self._n_batches = n_batches
        self._current = 0
        self._d_input = torch.randn(1, K, dtype=torch.float16, device=device)
        self._cache = None
    def get_batch_size(self): return 1
    def get_batch(self, names):
        if self._current >= self._n_batches: return None
        self._current += 1
        self._d_input.normal_()
        return [self._d_input.data_ptr()]
    def read_calibration_cache(self): return self._cache
    def write_calibration_cache(self, cache): self._cache = cache


def build_fused_mlp_engine(gate_w, up_w, down_w, hidden, intermediate, method, max_batch):
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)
    config.set_flag(trt.BuilderFlag.FP16)
    if method == "w8a8":
        config.set_flag(trt.BuilderFlag.INT8)
        calibrator = _Calibrator(hidden, device, n_batches=20)
        config.int8_calibrator = calibrator

    x_input = network.add_input("input", trt.float16, (-1, hidden))
    profile = builder.create_optimization_profile()
    profile.set_shape("input", min=(1, hidden), opt=(1, hidden), max=(max_batch, hidden))
    config.add_optimization_profile(profile)

    gate_const = network.add_constant((intermediate, hidden), trt.Weights(gate_w))
    gate_t = network.add_shuffle(gate_const.get_output(0))
    gate_t.first_transpose = (1, 0)
    gate_mm = network.add_matrix_multiply(x_input, trt.MatrixOperation.NONE, gate_t.get_output(0), trt.MatrixOperation.NONE)

    sigmoid = network.add_activation(gate_mm.get_output(0), trt.ActivationType.SIGMOID)
    silu = network.add_elementwise(gate_mm.get_output(0), sigmoid.get_output(0), trt.ElementWiseOperation.PROD)

    up_const = network.add_constant((intermediate, hidden), trt.Weights(up_w))
    up_t = network.add_shuffle(up_const.get_output(0))
    up_t.first_transpose = (1, 0)
    up_mm = network.add_matrix_multiply(x_input, trt.MatrixOperation.NONE, up_t.get_output(0), trt.MatrixOperation.NONE)

    mul = network.add_elementwise(silu.get_output(0), up_mm.get_output(0), trt.ElementWiseOperation.PROD)

    down_const = network.add_constant((hidden, intermediate), trt.Weights(down_w))
    down_t = network.add_shuffle(down_const.get_output(0))
    down_t.first_transpose = (1, 0)
    down_mm = network.add_matrix_multiply(mul.get_output(0), trt.MatrixOperation.NONE, down_t.get_output(0), trt.MatrixOperation.NONE)

    out = down_mm.get_output(0)
    out.name = "output"
    out.dtype = trt.float16
    network.mark_output(out)

    print(f"  Building {method} engine...", end=" ", flush=True)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("build failed")
    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(serialized)
    print("OK")
    return engine


def run_test(engine, x, out_fp16, label):
    M, hidden = x.shape
    ctx = engine.create_execution_context()
    stream = torch.cuda.current_stream().cuda_stream
    output = torch.empty(M, hidden, dtype=torch.float16, device=device)
    ctx.set_input_shape("input", (M, hidden))
    ctx.set_tensor_address("input", x.data_ptr())
    ctx.set_tensor_address("output", output.data_ptr())
    ctx.execute_async_v3(stream)
    torch.cuda.synchronize()
    cos = torch.nn.functional.cosine_similarity(
        out_fp16.float().flatten(), output.float().flatten(), dim=0
    ).item()
    print(f"  {label}: output[:5] = {output[0, :5]}")
    print(f"  {label}: cosine = {cos:.6f}, all_zero = {(output == 0).all().item()}")


hidden = 2048
intermediate = 5632
max_batch = 64

# === Test A: random init weights (same as test_trt_fused_mlp.py) ===
print("=== Test A: Random init weights ===")
qwen_config = Qwen3Config(hidden_size=hidden, intermediate_size=intermediate, hidden_act="silu")
mlp_rand = Qwen3MLP(qwen_config).half().to(device).eval()
gate_rand = mlp_rand.gate_proj.weight.data.cpu().to(torch.float16).numpy()
up_rand = mlp_rand.up_proj.weight.data.cpu().to(torch.float16).numpy()
down_rand = mlp_rand.down_proj.weight.data.cpu().to(torch.float16).numpy()

print(f"  weight stats: gate std={np.std(gate_rand):.4f}, range=[{gate_rand.min():.4f}, {gate_rand.max():.4f}]")

x = torch.randn(1, hidden, dtype=torch.float16, device=device)
with torch.no_grad():
    out_rand = mlp_rand(x)

engine_rand = build_fused_mlp_engine(gate_rand, up_rand, down_rand, hidden, intermediate, "w8a8", max_batch)
run_test(engine_rand, x, out_rand, "random_weights")

# === Test B: real Qwen3-1.7B weights ===
print("\n=== Test B: Real Qwen3-1.7B weights ===")
from model.qwen3 import Qwen3ForCausalLM
model = Qwen3ForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", torch_dtype=torch.float16, device_map=device)
model.eval()

mlp_real = model.model.layers[0].mlp
gate_real = mlp_real.gate_proj.weight.data.cpu().to(torch.float16).numpy()
up_real = mlp_real.up_proj.weight.data.cpu().to(torch.float16).numpy()
down_real = mlp_real.down_proj.weight.data.cpu().to(torch.float16).numpy()

print(f"  weight stats: gate std={np.std(gate_real):.4f}, range=[{gate_real.min():.4f}, {gate_real.max():.4f}]")

# Use same x
with torch.no_grad():
    out_real = mlp_real(x)

del model
torch.cuda.empty_cache()

engine_real = build_fused_mlp_engine(gate_real, up_real, down_real, hidden, intermediate, "w8a8", max_batch)
run_test(engine_real, x, out_real, "real_weights")
