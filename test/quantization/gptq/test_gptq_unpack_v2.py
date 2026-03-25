"""
Correctly unpack GPTQ-Int8 weights using bit shifting (no byte tricks).
"""

import torch
import time
import json
from safetensors import safe_open
from huggingface_hub import hf_hub_download

MODEL = "Qwen/Qwen3-1.7B-GPTQ-Int8"


def unpack_qweight_8bit(qweight: torch.Tensor) -> torch.Tensor:
    """
    Unpack 8-bit GPTQ qweight from int32.
    qweight: [K/4, N] int32 -> [K, N] uint8 (as int32 for safety)

    Packing: row i of qweight contains 4 rows:
      row 4*i+0 = (qweight[i] >> 0) & 0xFF
      row 4*i+1 = (qweight[i] >> 8) & 0xFF
      row 4*i+2 = (qweight[i] >> 16) & 0xFF
      row 4*i+3 = (qweight[i] >> 24) & 0xFF
    """
    packed_k, n = qweight.shape
    unpacked = torch.zeros(packed_k * 4, n, dtype=torch.int32)
    for j in range(4):
        unpacked[j::4] = (qweight >> (j * 8)) & 0xFF
    return unpacked


def unpack_qzeros_8bit(qzeros: torch.Tensor) -> torch.Tensor:
    """
    Unpack 8-bit GPTQ qzeros from int32.
    qzeros: [n_groups, N/4] int32 -> [n_groups, N] uint8 (as int32)

    Packing along N dimension:
      col 4*j+0 = (qzeros[:, j] >> 0) & 0xFF
      col 4*j+1 = (qzeros[:, j] >> 8) & 0xFF
      col 4*j+2 = (qzeros[:, j] >> 16) & 0xFF
      col 4*j+3 = (qzeros[:, j] >> 24) & 0xFF
    """
    n_groups, packed_n = qzeros.shape
    unpacked = torch.zeros(n_groups, packed_n * 4, dtype=torch.int32)
    for j in range(4):
        unpacked[:, j::4] = (qzeros >> (j * 8)) & 0xFF
    return unpacked


def dequantize_gptq_8bit(qweight, scales, qzeros, g_idx):
    """Full dequantization of GPTQ 8-bit weight to FP16."""
    w_uint8 = unpack_qweight_8bit(qweight)  # [K, N] as int32 (uint8 values)
    z_uint8 = unpack_qzeros_8bit(qzeros)    # [n_groups, N] as int32

    K, N = w_uint8.shape
    w_fp16 = torch.zeros(K, N, dtype=torch.float16)

    for k in range(K):
        g = g_idx[k].item()
        w_fp16[k] = (w_uint8[k] - z_uint8[g]).to(torch.float16) * scales[g]

    return w_fp16


# Load weights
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

w_uint8 = unpack_qweight_8bit(qweight)
z_uint8 = unpack_qzeros_8bit(qzeros)

print(f"Unpacked weight (uint8): shape={w_uint8.shape}, range=[{w_uint8.min()}, {w_uint8.max()}]")
print(f"Unpacked zeros (uint8):  shape={z_uint8.shape}, range=[{z_uint8.min()}, {z_uint8.max()}]")
print(f"Zeros unique values: {z_uint8.unique().tolist()}")
print(f"g_idx: range=[{g_idx.min()}, {g_idx.max()}], sequential={torch.equal(g_idx, torch.arange(len(g_idx)) // group_size)}")

# Dequantize
print("\nDequantizing...")
w_fp16_dequant = dequantize_gptq_8bit(qweight, scales, qzeros, g_idx)
print(f"Dequant range: [{w_fp16_dequant.min():.4f}, {w_fp16_dequant.max():.4f}]")

# Compare with FP16 original
print("\n=== Comparing with FP16 model ===")
from transformers import AutoModelForCausalLM
model_fp16 = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-1.7B", torch_dtype=torch.float16, device_map="cpu"
)
w_fp16_orig = model_fp16.model.layers[0].self_attn.q_proj.weight.data  # [N, K]
del model_fp16

# GPTQ weight is [K, N], FP16 is [N, K]
cosine = torch.nn.functional.cosine_similarity(
    w_fp16_orig.t().flatten().float(),
    w_fp16_dequant.flatten().float(),
    dim=0,
).item()
max_diff = (w_fp16_orig.t().float() - w_fp16_dequant.float()).abs().max().item()
print(f"Cosine similarity: {cosine:.6f}")
print(f"Max abs diff:      {max_diff:.6f}")

if cosine < 0.5:
    # Try transposed
    cosine_t = torch.nn.functional.cosine_similarity(
        w_fp16_orig.flatten().float(),
        w_fp16_dequant.flatten().float(),
        dim=0,
    ).item()
    print(f"Cosine (non-transposed): {cosine_t:.6f}")

    # Debug: check a small patch
    print(f"\nFP16 orig [0:4, 0:4]:\n{w_fp16_orig[:4, :4]}")
    print(f"\nDequant [0:4, 0:4]:\n{w_fp16_dequant[:4, :4]}")
    print(f"\nDequant transposed [0:4, 0:4]:\n{w_fp16_dequant.t()[:4, :4]}")

# If dequant is correct, benchmark _int_mm
if cosine > 0.9:
    print("\n=== Benchmark: GPTQ INT8 via _int_mm ===")

    # For _int_mm, we need signed int8 weights
    # Convert: signed_int8 = uint8 - zero_point (typically 128)
    zero_point = z_uint8[0, 0].item()  # should be same for all (sym)
    print(f"Zero point: {zero_point}")

    w_int8 = (w_uint8 - zero_point).clamp(-128, 127).to(torch.int8).cuda()

    # Per-column scale = mean of group scales
    col_scale = scales.mean(dim=0, keepdim=True).cuda()

    for M in [17, 33]:
        x = torch.randn(M, w_int8.shape[0], dtype=torch.float16, device="cuda")
        w_fp16_gpu = w_fp16_dequant.cuda()

        # FP16 baseline
        for _ in range(10):
            torch.mm(x, w_fp16_gpu.t())
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(200):
            torch.mm(x, w_fp16_gpu.t())
        torch.cuda.synchronize()
        fp16_ms = (time.time() - t0) / 200 * 1000

        # _int_mm
        def int_mm_forward(x, w_int8, col_scale):
            x_scale = x.abs().amax(dim=1, keepdim=True) / 127.0
            x_int8 = (x / x_scale).round().clamp(-128, 127).to(torch.int8)
            out = torch._int_mm(x_int8, w_int8)
            return out.to(torch.float16) * (x_scale * col_scale)

        for _ in range(10):
            int_mm_forward(x, w_int8, col_scale)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(200):
            int_mm_forward(x, w_int8, col_scale)
        torch.cuda.synchronize()
        int8_ms = (time.time() - t0) / 200 * 1000

        # Correctness
        ref = torch.mm(x, w_fp16_gpu.t())
        out = int_mm_forward(x, w_int8, col_scale)
        cos = torch.nn.functional.cosine_similarity(
            ref.flatten().float(), out.flatten().float(), dim=0
        ).item()

        print(f"  M={M}: FP16={fp16_ms:.3f}ms, INT8={int8_ms:.3f}ms, "
              f"speedup={fp16_ms/int8_ms:.2f}x, cosine={cos:.4f}")
else:
    print("\nDequant quality too low, skipping benchmark. Investigating format...")
