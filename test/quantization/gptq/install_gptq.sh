#!/bin/bash
set -e

echo "=== Installing optimum ==="
pip install optimum

echo "=== Installing auto-gptq ==="
pip install auto-gptq

echo "=== Verify ==="
python3 -c "
import optimum; print('optimum:', optimum.__version__)
import auto_gptq; print('auto-gptq:', auto_gptq.__version__)
"
echo "=== Done ==="
