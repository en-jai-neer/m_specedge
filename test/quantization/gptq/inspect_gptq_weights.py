"""
Inspect Qwen3-1.7B-GPTQ-Int8 safetensors to understand the weight format.
If we can unpack the weights ourselves, we don't need auto-gptq.
"""

import os

MODEL = "Qwen/Qwen3-1.7B-GPTQ-Int8"

# Download just the config and safetensors index
from huggingface_hub import hf_hub_download, snapshot_download

print(f"Downloading {MODEL} metadata...")
config_path = hf_hub_download(MODEL, "config.json")
try:
    index_path = hf_hub_download(MODEL, "model.safetensors.index.json")
    import json
    with open(index_path) as f:
        index = json.load(f)
    print(f"Number of safetensors files: {len(set(index['weight_map'].values()))}")
    files = sorted(set(index['weight_map'].values()))
except:
    files = ["model.safetensors"]
    print("Single safetensors file")

with open(config_path) as f:
    import json
    config = json.load(f)

print(f"\nQuantization config:")
quant_config = config.get("quantization_config", {})
for k, v in quant_config.items():
    print(f"  {k}: {v}")

# Download first safetensors file and inspect
print(f"\nDownloading {files[0]}...")
sf_path = hf_hub_download(MODEL, files[0])

from safetensors import safe_open

print(f"\nInspecting tensors in {files[0]}:")
with safe_open(sf_path, framework="pt") as f:
    keys = f.keys()

    # Show first layer's tensors
    layer0_keys = sorted([k for k in keys if "layers.0." in k])
    print(f"\nLayer 0 tensors ({len(layer0_keys)}):")
    for k in layer0_keys:
        t = f.get_tensor(k)
        print(f"  {k}: shape={list(t.shape)}, dtype={t.dtype}")

    # Also show any non-layer tensors
    other_keys = [k for k in keys if "layers." not in k][:10]
    if other_keys:
        print(f"\nOther tensors:")
        for k in other_keys:
            t = f.get_tensor(k)
            print(f"  {k}: shape={list(t.shape)}, dtype={t.dtype}")

    # Detailed look at one qweight
    for k in layer0_keys:
        if "q_proj" in k:
            t = f.get_tensor(k)
            print(f"\nDetailed: {k}")
            print(f"  shape: {list(t.shape)}")
            print(f"  dtype: {t.dtype}")
            print(f"  min: {t.min().item()}, max: {t.max().item()}")
            if t.dtype == torch.int32:
                print(f"  (packed int32 — need to unpack to int8)")
                # For 8-bit, each int32 contains 4 int8 values
                sample = t[0, :4].numpy()
                print(f"  sample int32 values: {sample}")
                # Try unpacking
                import numpy as np
                unpacked = np.frombuffer(sample.tobytes(), dtype=np.int8)
                print(f"  unpacked int8 values: {unpacked}")
            elif t.dtype == torch.int8:
                print(f"  (already int8 — no unpacking needed!)")
            break
