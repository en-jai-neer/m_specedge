#!/usr/bin/env bash
# Start server on port 8000 for sweep experiments
cd /net/netscratch/cahn45/specedge || exit 1
export SPECEDGE_SERVER_PORT=8000

# Conda env absolute paths (ARM kingpin)
CONDA_ENV=/nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin
PYTHON=$CONDA_ENV/bin/python
export LD_LIBRARY_PATH=$CONDA_ENV/lib:$LD_LIBRARY_PATH
export PYTHONPATH=/nethome/cahn45/USERSCRATCH/specedge/src:$PYTHONPATH

CONFIG=${1:-config/specedge_specbench_ext_lat100_sm85.yaml}
exec $PYTHON -O src/script/batch_server.py --config "$CONFIG"
