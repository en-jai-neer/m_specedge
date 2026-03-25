import torch

print("CUDA:", torch.cuda.get_device_name(0))
print("Compute cap:", torch.cuda.get_device_capability(0))

try:
    import auto_gptq
    print("auto-gptq:", auto_gptq.__version__)
except ImportError:
    print("auto-gptq: NOT installed")

try:
    from transformers import GPTQConfig
    print("GPTQConfig: OK")
except ImportError:
    print("GPTQConfig: NOT available")

try:
    from optimum.gptq import GPTQQuantizer
    print("optimum GPTQ: OK")
except ImportError:
    print("optimum GPTQ: NOT available")

import os
hub_dir = os.path.join(os.environ.get("HF_HOME", "~/.cache/huggingface"), "hub")
if os.path.exists(hub_dir):
    print("\nCached Qwen models:")
    for d in sorted(os.listdir(hub_dir)):
        if "qwen" in d.lower():
            print(f"  {d}")
