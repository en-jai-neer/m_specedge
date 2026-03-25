"""
Manually unpack GPTQ-Int8 weights and use _int_mm on Jetson.
No auto-gptq needed.
"""

import torch
import time
import json
from safetensors import safe_open
from huggingface_hub import hf_hub_download

MODEL = "Qwen/Qwen3-1.7B-GPTQ-Int8"


def unpack_int32_to_int8(qweight: torch.Tensor) -> torch.Tensor:
    """
    Unpack int32 tensor to int8.
    Each int32 contains 4 int8 values packed along dim=0.
    qweight shape: [K/4, N] -> output shape: [K, N]
    """
    # View as uint8 bytes, then reinterpret as int8
    # int32 is 4 bytes in little-endian: byte0=LSB, byte3=MSB
    packed_k, n = qweight.shape
    # Move to CPU for byte manipulation, then back to GPU
    raw_bytes = qweight.cpu().numpy().view("uint8").reshape(packed_k, n, 4)
    # Transpose to get [4, packed_k, N] then reshape to [K, N]
    unpacked = torch.from_numpy(
        raw_bytes.transpose(2, 0, 1).reshape(packed_k * 4, n).astype("int8").copy()
    )
    return unpacked


def unpack_qzeros(qzeros: torch.Tensor) -> torch.Tensor:
    """Unpack qzeros the same way as qweight."""
    packed_g, n = qzeros.shape
    raw_bytes = qzeros.cpu().numpy().view("uint8").reshape(packed_g, n, 4)
    unpacked = torch.from_numpy(
        raw_bytes.transpose(2, 0, 1).reshape(packed_g * 4, n).astype("int8").copy()
    )
    return unpacked


# Load GPTQ model weights
print(f"Loading {MODEL}...")
sf_path = hf_hub_download(MODEL, "model.safetensors")
config_path = hf_hub_download(MODEL, "config.json")

with open(config_path) as f:
    config = json.load(f)
quant_config = config["quantization_config"]
group_size = quant_config["group_size"]
print(f"group_size: {group_size}, bits: {quant_config['bits']}, sym: {quant_config['sym']}")

# Test on q_proj layer 0
print("\n=== Unpacking q_proj (layer 0) ===")
with safe_open(sf_path, framework="pt") as f:
    qweight = f.get_tensor("model.layers.0.self_attn.q_proj.qweight")
    scales = f.get_tensor("model.layers.0.self_attn.q_proj.scales")
    qzeros = f.get_tensor("model.layers.0.self_attn.q_proj.qzeros")
    g_idx = f.get_tensor("model.layers.0.self_attn.q_proj.g_idx")

print(f"qweight: {qweight.shape} {qweight.dtype}")
print(f"scales:  {scales.shape} {scales.dtype}")
print(f"qzeros:  {qzeros.shape} {qzeros.dtype}")
print(f"g_idx:   {g_idx.shape} {g_idx.dtype}")

# Unpack
w_int8 = unpack_int32_to_int8(qweight)
zeros = unpack_qzeros(qzeros)
print(f"\nUnpacked weight: {w_int8.shape} {w_int8.dtype}")
print(f"Unpacked zeros:  {zeros.shape} {zeros.dtype}")
print(f"Weight range: [{w_int8.min()}, {w_int8.max()}]")
print(f"Zeros range:  [{zeros.min()}, {zeros.max()}]")
print(f"g_idx range:  [{g_idx.min()}, {g_idx.max()}]")

# Check if zeros are actually zero (sym=True should mean this)
print(f"Zeros all zero: {(zeros == 0).all()}")

# Dequantize to FP16 for correctness check
K, N = w_int8.shape
n_groups = K // group_size

# Method: for each row, use its group's scale
w_fp16_dequant = torch.zeros(K, N, dtype=torch.float16)
for g in range(n_groups):
    start = g * group_size
    end = (g + 1) * group_size
    w_fp16_dequant[start:end] = w_int8[start:end].to(torch.float16) * scales[g]

print(f"\nDequantized weight: {w_fp16_dequant.shape}")
print(f"Dequant range: [{w_fp16_dequant.min():.4f}, {w_fp16_dequant.max():.4f}]")

# Also load FP16 model's q_proj for comparison
print("\n=== Comparing with FP16 model ===")
from transformers import AutoModelForCausalLM
model_fp16 = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-1.7B", torch_dtype=torch.float16, device_map="cpu"
)
w_fp16_orig = model_fp16.model.layers[0].self_attn.q_proj.weight.data  # [N, K]
print(f"FP16 weight: {w_fp16_orig.shape}")

# Compare (note: GPTQ weight is [K, N], FP16 is [N, K])
cosine = torch.nn.functional.cosine_similarity(
    w_fp16_orig.t().flatten().float(),
    w_fp16_dequant.flatten().float(),
    dim=0,
).item()
print(f"Cosine similarity (dequant vs FP16): {cosine:.6f}")
print(f"Max abs diff: {(w_fp16_orig.t().float() - w_fp16_dequant.float()).abs().max():.6f}")

# Benchmark _int_mm with GPTQ weights
print("\n=== Benchmark: GPTQ INT8 via _int_mm ===")
w_int8_gpu = w_int8.to("cuda")
scales_gpu = scales.to("cuda")

for M in [17, 33]:
    x_fp16 = torch.randn(M, K, dtype=torch.float16, device="cuda")

    # FP16 baseline
    w_fp16_gpu = w_fp16_dequant.to("cuda")
    for _ in range(10):
        torch.mm(x_fp16, w_fp16_gpu.t())
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(200):
        torch.mm(x_fp16, w_fp16_gpu.t())
    torch.cuda.synchronize()
    fp16_ms = (time.time() - t0) / 200 * 1000

    # _int_mm with dynamic activation quantization
    def gptq_int_mm(x, w_int8, scales, group_size):
        M, K = x.shape
        x_scale = x.abs().amax(dim=1, keepdim=True) / 127.0
        x_int8 = (x / x_scale).round().clamp(-128, 127).to(torch.int8)
        out_int32 = torch._int_mm(x_int8, w_int8)  # [M, N]
        # Apply per-group weight scales
        # For simplicity, use average scale (approximate)
        # Proper: need to apply group-wise in the output
        out_fp16 = out_int32.to(torch.float16) * x_scale
        # Apply weight scales per group (sum contributions)
        # Actually for _int_mm, we need a single scale per column
        # Group-wise scales make this harder...
        return out_fp16

    # Simpler: use per-column scale (average across groups)
    col_scale = scales.mean(dim=0, keepdim=True).to("cuda")  # [1, N]

    def gptq_int_mm_simple(x, w_int8, col_scale):
        x_scale = x.abs().amax(dim=1, keepdim=True) / 127.0
        x_int8 = (x / x_scale).round().clamp(-128, 127).to(torch.int8)
        out_int32 = torch._int_mm(x_int8, w_int8)  # [M, N]
        return out_int32.to(torch.float16) * (x_scale * col_scale)

    for _ in range(10):
        gptq_int_mm_simple(x_fp16, w_int8_gpu, col_scale)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(200):
        gptq_int_mm_simple(x_fp16, w_int8_gpu, col_scale)
    torch.cuda.synchronize()
    int8_ms = (time.time() - t0) / 200 * 1000

    # Correctness
    out_fp16_ref = torch.mm(x_fp16, w_fp16_gpu.t())
    out_int8 = gptq_int_mm_simple(x_fp16, w_int8_gpu, col_scale)
    cos = torch.nn.functional.cosine_similarity(
        out_fp16_ref.flatten().float(), out_int8.flatten().float(), dim=0
    ).item()

    print(f"\n  M={M}: FP16={fp16_ms:.3f}ms, INT8={int8_ms:.3f}ms, "
          f"speedup={fp16_ms/int8_ms:.2f}x, cosine={cos:.4f}")

del model_fp16
print("\nDone!")
