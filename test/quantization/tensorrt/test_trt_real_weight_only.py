"""Minimal: test_trt_fused_mlp.py build function with real Qwen3-1.7B weights only."""
import sys
sys.path.insert(0, "src")

import numpy as np
import torch
import tensorrt as trt
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP

device = "cuda:0"
torch.manual_seed(42)
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

# Load real weights
print("Loading Qwen3-1.7B...")
from model.qwen3 import Qwen3ForCausalLM
model = Qwen3ForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", torch_dtype=torch.float16, device_map=device)
model.eval()

mlp = model.model.layers[0].mlp
hidden = model.config.hidden_size       # 2048
intermediate = model.config.intermediate_size  # 5632

gate_w = mlp.gate_proj.weight.data.cpu().to(torch.float16).numpy()
up_w = mlp.up_proj.weight.data.cpu().to(torch.float16).numpy()
down_w = mlp.down_proj.weight.data.cpu().to(torch.float16).numpy()

print(f"gate: std={np.std(gate_w):.6f}, range=[{gate_w.min():.4f}, {gate_w.max():.4f}]")
print(f"up:   std={np.std(up_w):.6f}, range=[{up_w.min():.4f}, {up_w.max():.4f}]")
print(f"down: std={np.std(down_w):.6f}, range=[{down_w.min():.4f}, {down_w.max():.4f}]")

# FP16 reference
x = torch.randn(1, hidden, dtype=torch.float16, device=device)
with torch.no_grad():
    out_fp16 = mlp(x)

del model
torch.cuda.empty_cache()
print(f"Model freed. GPU: {torch.cuda.memory_allocated(device)/1024**2:.0f} MB")

# === Exact build from test_trt_fused_mlp.py ===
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

builder = trt.Builder(TRT_LOGGER)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)
config.set_flag(trt.BuilderFlag.FP16)
config.set_flag(trt.BuilderFlag.INT8)
calibrator = _Calibrator(hidden, device, n_batches=20)
config.int8_calibrator = calibrator

x_input = network.add_input("input", trt.float16, (-1, hidden))
profile = builder.create_optimization_profile()
profile.set_shape("input", min=(1, hidden), opt=(1, hidden), max=(64, hidden))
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

print("Building engine...", flush=True)
serialized = builder.build_serialized_network(network, config)
if serialized is None:
    print("BUILD FAILED!")
    exit(1)

runtime = trt.Runtime(TRT_LOGGER)
engine = runtime.deserialize_cuda_engine(serialized)
print("OK")

# Run
ctx = engine.create_execution_context()
stream = torch.cuda.current_stream().cuda_stream
output = torch.empty(1, hidden, dtype=torch.float16, device=device)
ctx.set_input_shape("input", (1, hidden))
ctx.set_tensor_address("input", x.data_ptr())
ctx.set_tensor_address("output", output.data_ptr())
ctx.execute_async_v3(stream)
torch.cuda.synchronize()

cos = torch.nn.functional.cosine_similarity(
    out_fp16.float().flatten(), output.float().flatten(), dim=0
).item()
print(f"output[:5] = {output[0, :5]}")
print(f"FP16[:5]   = {out_fp16[0, :5]}")
print(f"cosine = {cos:.6f}, all_zero = {(output == 0).all().item()}")
