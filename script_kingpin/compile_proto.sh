#!/usr/bin/env bash
    
# move to project root directory
cd "$(dirname $0)/.." || { echo "Failed to change dicrectory to project root"; exit 1; }

eval "$(conda shell.bash hook 2>/dev/null)"
conda activate specedge_kingpin || { echo "Failed to activate conda environment"; exit 1; }
    
python -m grpc_tools.protoc \
    --proto_path=. \
    --python_out=./src/specedge_grpc \
    --grpc_python_out=./src/specedge_grpc \
    --pyi_out=./src/specedge_grpc \
    specedge.proto
