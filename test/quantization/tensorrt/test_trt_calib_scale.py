"""Test: does calibration activation scale fix the zeros issue with real weights?"""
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
hidden = model.config.hidden_size
intermediate = model.config.intermediate_size

gate_w = mlp.gate_proj.weight.data.cpu().to(torch.float16).numpy()
up_w = mlp.up_proj.weight.data.cpu().to(torch.float16).numpy()
down_w = mlp.down_proj.weight.data.cpu().to(torch.float16).numpy()

# FP16 reference
x = torch.randn(1, hidden, dtype=torch.float16, device=device)
with torch.no_grad():
    out_fp16 = mlp(x)

# Also capture what a real MLP input looks like
# Run model forward to get the actual activation scale at layer 0 MLP input
mlp_input_sample = []
def hook_fn(module, inp, out):
    mlp_input_sample.append(inp[0].detach().clone())

handle = mlp.register_forward_hook(hook_fn)
with torch.inference_mode():
    # Just run one forward through the MLP with our test input
    _ = mlp(x)
handle.remove()
real_activation_std = mlp_input_sample[0].std().item()
print(f"Real activation std at MLP input: {real_activation_std:.4f}")

del model
torch.cuda.empty_cache()


class ScaledCalibrator(trt.IInt8EntropyCalibrator2):
    """Calibrator with configurable activation scale."""
    def __init__(self, K, device, scale=1.0, n_batches=20):
        super().__init__()
        self._n_batches = n_batches
        self._current = 0
        self._d_input = torch.randn(1, K, dtype=torch.float16, device=device) * scale
        self._scale = scale
        self._cache = None
    def get_batch_size(self): return 1
    def get_batch(self, names):
        if self._current >= self._n_batches: return None
        self._current += 1
        self._d_input.normal_()
        self._d_input.mul_(self._scale)
        return [self._d_input.data_ptr()]
    def read_calibration_cache(self): return self._cache
    def write_calibration_cache(self, cache): self._cache = cache


def build_and_test(gate_w, up_w, down_w, hidden, intermediate, calibrator, label):
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.INT8)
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

    print(f"  Building {label}...", end=" ", flush=True)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        print("FAILED!")
        return
    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(serialized)
    print("OK")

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
    print(f"  {label}: cosine={cos:.6f}, all_zero={(output == 0).all().item()}, output[:5]={output[0,:5]}")


# Test different calibration scales
for scale in [1.0, 0.2, 0.05, real_activation_std]:
    label = f"scale={scale:.4f}"
    cal = ScaledCalibrator(hidden, device, scale=scale, n_batches=20)
    build_and_test(gate_w, up_w, down_w, hidden, intermediate, cal, label)

print("\nDone.")
