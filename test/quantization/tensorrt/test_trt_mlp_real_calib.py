"""Fused TRT MLP with REAL calibration data from Qwen3-1.7B."""
import sys
sys.path.insert(0, "src")

import time
import numpy as np
import torch
import tensorrt as trt
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP

device = "cuda:0"
torch.manual_seed(42)

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


# Step 1: Load real model and capture MLP input activations
print("=== Loading Qwen3-1.7B to capture MLP activations ===")
from model.qwen3 import Qwen3ForCausalLM
from model.cache import KVCache

model = Qwen3ForCausalLM.from_pretrained(
    "Qwen/Qwen3-1.7B", torch_dtype=torch.float16, device_map=device
)
model.eval()

config = model.config
max_len = 256

kv_cache = KVCache(
    config=config, batch_size=1, max_n_beams=32,
    max_len=max_len, device=device, dtype=torch.float16,
)

# Collect MLP input activations from layer 0 using hooks
mlp_inputs = []

def hook_fn(module, input, output):
    mlp_inputs.append(input[0].detach().clone())

# Register hook on layer 0's MLP
handle = model.model.layers[0].mlp.register_forward_hook(hook_fn)

# Run a few forward passes with different random tokens
print("Capturing activations...")
with torch.inference_mode():
    kv_cache.seq_indices = kv_cache.seq_indices[:1]
    for i in range(50):
        input_ids = torch.randint(0, config.vocab_size, (1, 1), device=device)
        position_ids = torch.tensor([[i % max_len]], dtype=torch.long, device=device)
        cache_batch_indices = torch.zeros(1, dtype=torch.long, device=device)
        cache_seq_indices = torch.tensor([i % max_len], dtype=torch.long, device=device)
        attention_mask = torch.zeros(1, 1, 1, max_len, dtype=torch.float16, device=device)
        attention_mask[:, :, :, :i+1] = 1.0
        from model.qwen3 import torch as _torch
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
print(f"Captured {len(mlp_inputs)} activation samples")
print(f"Activation range: [{mlp_inputs[0].min().item():.4f}, {mlp_inputs[0].max().item():.4f}]")
print(f"Activation std: {mlp_inputs[0].std().item():.4f}")

# Stack all activations for calibration, squeeze to 2D [N, hidden]
calib_data = torch.cat(mlp_inputs, dim=0).squeeze(1)  # [N, hidden]
print(f"Calibration data shape: {calib_data.shape}")


# Step 2: Calibrator using real activations
class RealCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, data_tensor):
        super().__init__()
        self._data = data_tensor  # [N, K] on GPU
        self._n_batches = data_tensor.shape[0]
        self._current = 0
        self._cache = None

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        if self._current >= self._n_batches:
            return None
        # Keep reference alive so TRT can read the pointer after return
        self._current_sample = self._data[self._current:self._current+1].contiguous()
        self._current += 1
        return [self._current_sample.data_ptr()]

    def read_calibration_cache(self):
        return self._cache

    def write_calibration_cache(self, cache):
        self._cache = cache


class RandomCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, K, device, n_batches=50):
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


def build_fused_mlp_engine(gate_w, up_w, down_w, hidden, intermediate, calibrator, max_batch):
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    bconfig = builder.create_builder_config()
    bconfig.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)
    bconfig.set_flag(trt.BuilderFlag.FP16)
    bconfig.set_flag(trt.BuilderFlag.INT8)
    bconfig.int8_calibrator = calibrator

    x_input = network.add_input("input", trt.float16, (-1, hidden))
    profile = builder.create_optimization_profile()
    profile.set_shape("input", min=(1, hidden), opt=(1, hidden), max=(max_batch, hidden))
    bconfig.add_optimization_profile(profile)

    # gate_proj
    gate_const = network.add_constant((intermediate, hidden), trt.Weights(gate_w))
    gate_t = network.add_shuffle(gate_const.get_output(0))
    gate_t.first_transpose = (1, 0)
    gate_mm = network.add_matrix_multiply(
        x_input, trt.MatrixOperation.NONE,
        gate_t.get_output(0), trt.MatrixOperation.NONE,
    )

    # SiLU
    sigmoid = network.add_activation(gate_mm.get_output(0), trt.ActivationType.SIGMOID)
    silu = network.add_elementwise(
        gate_mm.get_output(0), sigmoid.get_output(0), trt.ElementWiseOperation.PROD,
    )

    # up_proj
    up_const = network.add_constant((intermediate, hidden), trt.Weights(up_w))
    up_t = network.add_shuffle(up_const.get_output(0))
    up_t.first_transpose = (1, 0)
    up_mm = network.add_matrix_multiply(
        x_input, trt.MatrixOperation.NONE,
        up_t.get_output(0), trt.MatrixOperation.NONE,
    )

    # silu(gate(x)) * up(x)
    mul = network.add_elementwise(
        silu.get_output(0), up_mm.get_output(0), trt.ElementWiseOperation.PROD,
    )

    # down_proj
    down_const = network.add_constant((hidden, intermediate), trt.Weights(down_w))
    down_t = network.add_shuffle(down_const.get_output(0))
    down_t.first_transpose = (1, 0)
    down_mm = network.add_matrix_multiply(
        mul.get_output(0), trt.MatrixOperation.NONE,
        down_t.get_output(0), trt.MatrixOperation.NONE,
    )

    out = down_mm.get_output(0)
    out.name = "output"
    out.dtype = trt.float16  # must be set BEFORE mark_output (warning is harmless)
    network.mark_output(out)

    serialized = builder.build_serialized_network(network, bconfig)
    if serialized is None:
        raise RuntimeError("Failed to build engine")

    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(serialized)

    # Debug: verify engine I/O types
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        dtype = engine.get_tensor_dtype(name)
        shape = engine.get_tensor_shape(name)
        mode = engine.get_tensor_mode(name)
        print(f"  Engine tensor '{name}': dtype={dtype}, shape={shape}, mode={mode}")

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


# Step 3: Get layer 0 MLP weights and keep a standalone copy for FP16 reference
mlp_layer0 = model.model.layers[0].mlp
gate_w = mlp_layer0.gate_proj.weight.data.cpu().to(torch.float16).numpy()
up_w = mlp_layer0.up_proj.weight.data.cpu().to(torch.float16).numpy()
down_w = mlp_layer0.down_proj.weight.data.cpu().to(torch.float16).numpy()

hidden = config.hidden_size       # 2048
intermediate = config.intermediate_size  # 5632
max_batch = 64

# Keep a standalone MLP copy for FP16 reference, then free the full model
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config
ref_config = Qwen3Config(
    hidden_size=hidden,
    intermediate_size=intermediate,
    hidden_act="silu",
)
ref_mlp = Qwen3MLP(ref_config).half().to(device).eval()
ref_mlp.gate_proj.weight.data.copy_(mlp_layer0.gate_proj.weight.data)
ref_mlp.up_proj.weight.data.copy_(mlp_layer0.up_proj.weight.data)
ref_mlp.down_proj.weight.data.copy_(mlp_layer0.down_proj.weight.data)

# Free the full model to reclaim GPU memory BEFORE building TRT engines
del model, mlp_layer0, kv_cache, mlp_inputs
torch.cuda.empty_cache()
print(f"GPU memory freed. Allocated: {torch.cuda.memory_allocated(device) / 1024**2:.0f} MB")

# Step 4: Compare random vs real calibration
print("\n=== Building engines ===")

print("Random calibration:")
random_calib = RandomCalibrator(hidden, device, n_batches=50)
engine_random = build_fused_mlp_engine(
    gate_w, up_w, down_w, hidden, intermediate, random_calib, max_batch
)

print("Real calibration:")
real_calib = RealCalibrator(calib_data)
engine_real = build_fused_mlp_engine(
    gate_w, up_w, down_w, hidden, intermediate, real_calib, max_batch
)

# Step 5: Benchmark
for M in [1, 33]:
    print(f"\n{'='*50}")
    print(f"M={M}")
    print(f"{'='*50}")

    if M <= calib_data.shape[0]:
        x = calib_data[:M].clone().contiguous()  # [M, hidden] 2D
    else:
        x = torch.randn(M, hidden, dtype=torch.float16, device=device)

    # FP16 reference
    with torch.no_grad():
        out_fp16 = ref_mlp(x)  # [M, hidden]
    t_fp16 = bench(lambda: ref_mlp(x))
    # Ensure out_fp16 is 2D for comparison
    out_fp16 = out_fp16.reshape(M, hidden)

    results = [("FP16", t_fp16, 1.0)]

    for name, engine in [("W8A8 (random)", engine_random), ("W8A8 (real)", engine_real)]:
        ctx = engine.create_execution_context()
        trt_stream = torch.cuda.Stream(device=device)
        stream_ptr = trt_stream.cuda_stream
        output = torch.empty(M, hidden, dtype=torch.float16, device=device)
        ctx.set_input_shape("input", (M, hidden))
        ctx.set_tensor_address("input", x.data_ptr())
        ctx.set_tensor_address("output", output.data_ptr())

        def run(c=ctx, s=stream_ptr):
            ok = c.execute_async_v3(s)
            if not ok:
                print(f"    WARNING: execute_async_v3 returned False!")

        t = bench(run)

        # Fresh output for correctness check
        output = torch.empty(M, hidden, dtype=torch.float16, device=device)
        ctx.set_tensor_address("output", output.data_ptr())
        run()
        trt_stream.synchronize()

        # Debug: check output values
        print(f"    {name} output sample: {output[0, :5]}")
        print(f"    FP16 output sample:   {out_fp16[0, :5]}")
        print(f"    TRT has NaN: {output.isnan().any().item()}, all zero: {(output == 0).all().item()}")

        cos = torch.nn.functional.cosine_similarity(
            out_fp16.float().flatten(), output.float().flatten(), dim=0
        ).item()
        results.append((name, t, cos))

    print(f"  {'Method':<20} {'Time':>8} {'Speedup':>8} {'Cosine':>8}")
    print(f"  {'-'*46}")
    for name, t, cos in results:
        speedup = t_fp16 / t
        print(f"  {name:<20} {t:>7.3f}ms {speedup:>7.2f}x {cos:>8.4f}")

print("\nDone.")
