#!/bin/bash
set -e

# Patch out linalg warmup (causes cusolver error on Jetson)
cat > /usr/local/lib/python3.10/dist-packages/gptqmodel/utils/linalg_warmup.py << 'PATCH'
def _run_cholesky_and_eigh(*args, **kwargs):
    return

def run_torch_linalg_warmup(*args, **kwargs):
    return
PATCH

echo "Patched linalg_warmup.py"

# Run the test (change as needed)
python3 /workspace/specedge/script/bench_fp16_vs_gptq.py
