#!/usr/bin/env bash

usage() {
    echo "Usage: $(basename $0) [options]" >&2
    echo "Options:" >&2
    echo "  -f <config_file>    Configuration file path (default: config/server_only.example.yaml)" >&2
    echo "  -h, --help          Show this help message and exit" >&2
}

if [[ "$@" =~ "--help" ]] || [[ "$@" =~ "-h" ]]; then
    usage
    exit 0
fi

# move to project root directory
cd "$(dirname $0)/.." || { echo "Failed to change dicrectory to project root"; exit 1; }

eval "$(conda shell.bash hook 2>/dev/null)"
conda activate specedge_kingpin || { echo "Failed to activate conda environment"; exit 1; }
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

config_file="config/server_only.example.yaml"
while getopts "f:rh" opt; do
    case "$opt" in
        f)
            config_file=$OPTARG
            ;;
        h)
            usage
            exit 0
            ;;
        \?)
            echo "Invalid option: -$OPTARG" >&2
            usage
            exit 1
            ;;
        :)
            echo "Option -$OPTARG requires an argument." >&2
            usage
            exit 1
            ;;
    esac
done
shift $((OPTIND-1))

python -O src/script/server_only.py --config "$config_file"
