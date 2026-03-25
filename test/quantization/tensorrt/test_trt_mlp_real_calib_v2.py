"""Fused TRT MLP: random vs real calibration comparison.

Based on test_trt_fused_mlp.py (known working), extended with real calibration data.
"""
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


class RandomCalibrator(trt.IInt8EntropyCalibrator2):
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


class RealCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, data_tensor):
        super().__init__()
        self._data = data_tensor  # [N, K] on GPU
        self._n_batches = data_tensor.shape[0]
        self._current = 0
        # Keep a persistent buffer for the current sample
        self._current_sample = data_tensor[0:1].contiguous()
        self._cache = None

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        if self._current >= self._n_batches:
            return None
        self._current_sample = self._data[self._current:self._current+1].contiguous()
        self._current += 1
        return [self._current_sample.data_ptr()]

    def read_calibration_cache(self):
        return self._cache

    def write_calibration_cache(self, cache):
        self._cache = cache


def build_fused_mlp_engine(gate_w, up_w, down_w, hidden, intermediate, calibrator, max_batch):
    """Build a single TRT engine for: down(silu(gate(x)) * up(x))

    Same topology as test_trt_fused_mlp.py, but takes calibrator directly.
    """
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)

    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.INT8)
    config.int8_calibrator = calibrator

    # Input: [M, hidden]
    x_input = network.add_input("input", trt.float16, (-1, hidden))

    profile = builder.create_optimization_profile()
    profile.set_shape("input", min=(1, hidden), opt=(1, hidden), max=(max_batch, hidden))
    config.add_optimization_profile(profile)

    # gate_proj weight constant [intermediate, hidden]
    gate_const = network.add_constant((intermediate, hidden), trt.Weights(gate_w))
    gate_t = network.add_shuffle(gate_const.get_output(0))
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
    up_t = network.add_shuffle(up_const.get_output(0))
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
    down_t = network.add_shuffle(down_const.get_output(0))
    down_t.first_transpose = (1, 0)
    down_mm = network.add_matrix_multiply(
        mul.get_output(0), trt.MatrixOperation.NONE,
        down_t.get_output(0), trt.MatrixOperation.NONE,
    )

    out = down_mm.get_output(0)
    out.name = "output"
    out.dtype = trt.float16
    network.mark_output(out)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("Failed to build engine")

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


# ======================================================================
# Step 1: Load real model and capture MLP activations
# ======================================================================
print("=== Loading Qwen3-1.7B to capture MLP activations ===")
from model.qwen3 import Qwen3ForCausalLM
from model.cache import KVCache

model = Qwen3ForCausalLM.from_pretrained(
    "Qwen/Qwen3-1.7B", torch_dtype=torch.float16, device_map=device
)
model.eval()

mconfig = model.config
max_len = 256

kv_cache = KVCache(
    config=mconfig, batch_size=1, max_n_beams=32,
    max_len=max_len, device=device, dtype=torch.float16,
)

# Collect MLP input activations from layer 0 using hooks
mlp_inputs = []

def hook_fn(module, input, output):
    mlp_inputs.append(input[0].detach().clone())

handle = model.model.layers[0].mlp.register_forward_hook(hook_fn)

print("Capturing activations...")
with torch.inference_mode():
    kv_cache.seq_indices = kv_cache.seq_indices[:1]
    for i in range(50):
        input_ids = torch.randint(0, mconfig.vocab_size, (1, 1), device=device)
        position_ids = torch.tensor([[i % max_len]], dtype=torch.long, device=device)
        cache_batch_indices = torch.zeros(1, dtype=torch.long, device=device)
        cache_seq_indices = torch.tensor([i % max_len], dtype=torch.long, device=device)
        attention_mask = torch.zeros(1, 1, 1, max_len, dtype=torch.float16, device=device)
        attention_mask[:, :, :, :i+1] = 1.0
        min_dtype = torch.finfo(torch.float16).min
        attention_mask = (attention_mask.eq(0.0)).to(dtype=torch.float16) * min_dtype

        model.forward(
            input_ids=input_ids,
            position_ids=position_ids,
            cache_batch_indices=cache_batch_indices,
            cache_seq_indices=cache_seq_indices,
            attention_mask=attention_mask,
            past_key_values=kv_cache,
        )

handle.remove()
calib_data = torch.cat(mlp_inputs, dim=0).squeeze(1)  # [N, hidden]
print(f"Captured {len(mlp_inputs)} samples, shape: {calib_data.shape}")
print(f"Activation range: [{calib_data.min().item():.4f}, {calib_data.max().item():.4f}]")
print(f"Activation std: {calib_data.std().item():.4f}")


# ======================================================================
# Step 2: Extract weights, create standalone MLP, free model
# ======================================================================
hidden = mconfig.hidden_size
intermediate = mconfig.intermediate_size

mlp_layer0 = model.model.layers[0].mlp
gate_w = mlp_layer0.gate_proj.weight.data.cpu().to(torch.float16).numpy()
up_w = mlp_layer0.up_proj.weight.data.cpu().to(torch.float16).numpy()
down_w = mlp_layer0.down_proj.weight.data.cpu().to(torch.float16).numpy()

# Standalone MLP for FP16 reference
ref_config = Qwen3Config(hidden_size=hidden, intermediate_size=intermediate, hidden_act="silu")
ref_mlp = Qwen3MLP(ref_config).half().to(device).eval()
ref_mlp.gate_proj.weight.data.copy_(mlp_layer0.gate_proj.weight.data)
ref_mlp.up_proj.weight.data.copy_(mlp_layer0.up_proj.weight.data)
ref_mlp.down_proj.weight.data.copy_(mlp_layer0.down_proj.weight.data)

del model, mlp_layer0, kv_cache, mlp_inputs
torch.cuda.empty_cache()
print(f"Model freed. GPU allocated: {torch.cuda.memory_allocated(device) / 1024**2:.0f} MB")

max_batch = 64


# ======================================================================
# Step 3: Build engines and benchmark
# ======================================================================
for M in [1, 33]:
    print(f"\n{'='*60}")
    print(f"M={M}")
    print(f"{'='*60}")

    if M <= calib_data.shape[0]:
        x = calib_data[:M].clone().contiguous()
    else:
        x = torch.randn(M, hidden, dtype=torch.float16, device=device)

    # FP16 reference
    with torch.no_grad():
        out_fp16 = ref_mlp(x).reshape(M, hidden)
    t_fp16 = bench(lambda: ref_mlp(x))
    print(f"  FP16: {t_fp16:.3f} ms")

    # W8A8 random calibration
    print("  Building W8A8 (random)...")
    random_calib = RandomCalibrator(hidden, device, n_batches=20)
    engine_random = build_fused_mlp_engine(
        gate_w, up_w, down_w, hidden, intermediate, random_calib, max_batch
    )
    t_rand, cos_rand = run_trt_test(engine_random, x, out_fp16, "W8A8 (random)")

    # W8A8 real calibration
    print("  Building W8A8 (real)...")
    real_calib = RealCalibrator(calib_data)
    engine_real = build_fused_mlp_engine(
        gate_w, up_w, down_w, hidden, intermediate, real_calib, max_batch
    )
    t_real, cos_real = run_trt_test(engine_real, x, out_fp16, "W8A8 (real)")

    print(f"\n  Summary (M={M}):")
    print(f"  {'Method':<20} {'Time':>8} {'Speedup':>8} {'Cosine':>8}")
    print(f"  {'-'*46}")
    print(f"  {'FP16':<20} {t_fp16:>7.3f}ms {'1.00x':>8} {'1.0000':>8}")
    print(f"  {'W8A8 (random)':<20} {t_rand:>7.3f}ms {t_fp16/t_rand:>7.2f}x {cos_rand:>8.4f}")
    print(f"  {'W8A8 (real)':<20} {t_real:>7.3f}ms {t_fp16/t_real:>7.2f}x {cos_real:>8.4f}")

print("\nDone.")
