#!/usr/bin/env bash
# Start server on port 9000 using GPU 1 (GPU 0 used by port 8000)
cd /net/netscratch/cahn45/specedge || exit 1
export SPECEDGE_SERVER_PORT=9000
# srun allocates the correct GPU, no CUDA_VISIBLE_DEVICES needed

# Conda env absolute paths (ARM kingpin)
CONDA_ENV=/nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin
PYTHON=$CONDA_ENV/bin/python
export LD_LIBRARY_PATH=$CONDA_ENV/lib:$LD_LIBRARY_PATH
export PYTHONPATH=/nethome/cahn45/USERSCRATCH/specedge/src:$PYTHONPATH

CONFIG=${1:-config/specedge_gsm8k_pro_nooff_20.yaml}
exec $PYTHON -O src/script/batch_server.py --config "$CONFIG"
