#!/usr/bin/env bash
    
# move to project root directory
cd "$(dirname $0)/.." || { echo "Failed to change dicrectory to project root"; exit 1; }

eval "$(conda shell.bash hook 2>/dev/null)"
conda activate specedge_kingpin || { echo "Failed to activate conda environment"; exit 1; }
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

if [ -n "$SPECEDGE_OPTIMIZATION" ] && [ "$SPECEDGE_OPTIMIZATION" -ge 1 ]; then
   python -O src/script/client.py
else 
    python src/script/client.py
fi
