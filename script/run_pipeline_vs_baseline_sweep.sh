#!/bin/bash
# Reproducible sweep: Pipeline vs Baseline (Fixed BL d=9) at 50ms one-way.
# Runs 6 datasets × 2 modes = 12 experiments.
#
# Prerequisites:
# - SLURM jobs allocated on kingpin1 (server) and quorra1 (client)
# - SSH key configured for cross-host comms
# - Set KINGPIN_JOB / QUORRA_JOB below to your job IDs
#
# Usage:
#   bash script/run_pipeline_vs_baseline_sweep.sh
# Results: result/demo/{baseline,pipeline}_50ms_<dataset>/
#
# Reference doc: docs/jitter_resilience_bc.md

cd "$(dirname "$0")/.."
SPECEDGE_DIR=$(pwd)

# ─── Configuration (edit these) ─────────────────────────────────────────────
KINGPIN_JOB=${KINGPIN_JOB:-128471}
QUORRA_JOB=${QUORRA_JOB:-128473}
RESULT_DIR=$SPECEDGE_DIR/result/demo
NQUERIES_DEFAULT=56
NQUERIES_SPECBENCH=32  # specbench: sample_req_cnt=8 × stride sampling = 32
PYTHON_SERVER=/nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin/bin/python
LD_PATH_SERVER=/nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin/lib

# ─── Helpers ────────────────────────────────────────────────────────────────
kill_server() {
    echo "[$(date '+%H:%M:%S')] Killing server..."
    local pids
    pids=$(srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c "pgrep -f batch_server" 2>/dev/null || true)
    if [ -n "$pids" ]; then
        for pid in $pids; do
            srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c "kill -9 $pid" 2>/dev/null || true
        done
    fi
    sleep 5
}

start_server() {
    local config=$1
    echo "[$(date '+%H:%M:%S')] Starting server (config=$config)..."
    srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c \
        "cd $SPECEDGE_DIR && export LD_LIBRARY_PATH=$LD_PATH_SERVER:\$LD_LIBRARY_PATH && SPECEDGE_SERVER_PORT=9000 $PYTHON_SERVER -O src/script/batch_server_pipeline.py --config $config" &

    echo "[$(date '+%H:%M:%S')] Waiting for model load..."
    sleep 30
    while true; do
        mem=$(srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c "nvidia-smi --query-gpu=memory.used --format=csv,noheader" 2>/dev/null | tr -d ' ')
        mem_num=${mem%%M*}
        if [ -n "$mem_num" ] && [ "$mem_num" -gt 20000 ] 2>/dev/null; then
            echo "[$(date '+%H:%M:%S')] Server ready (GPU: $mem)"
            sleep 10
            return 0
        fi
        sleep 5
    done
}

run_client() {
    local config=$1; local mode=$2; local name=$3
    local env_vars=""
    if [ "$mode" = "pipeline" ]; then
        env_vars="SPECEDGE_PIPELINED=1 SPECEDGE_USE_BREAK_DEPTH=1 SPECEDGE_USE_JITTER_CAP=1"
    fi
    echo "[$(date '+%H:%M:%S')] Starting client $name (mode=$mode)..."
    srun --jobid=$QUORRA_JOB --overlap --cpu-bind=none bash -c \
        "cd $SPECEDGE_DIR && source .venv/bin/activate && $env_vars python src/script/client_host.py --config $config" > /tmp/cl_${name}.log 2>&1 &
    sleep 5
}

wait_for_experiment() {
    local name=$1; local dir=$2; local target=$3
    echo "[$(date '+%H:%M:%S')] Waiting for $name ($target queries)..."
    while true; do
        n=$(grep -c 'request_summary' "$dir/client_0.jsonl" 2>/dev/null | head -1)
        n=${n:-0}
        if [ "$n" -ge "$target" ] 2>/dev/null; then
            echo "[$(date '+%H:%M:%S')] $name DONE ($n/$target)"
            return 0
        fi
        sleep 20
    done
}

# ─── Run sweep ──────────────────────────────────────────────────────────────
DATASETS="gsm8k math500 humaneval ifeval mmlu_pro specbench"

for ds in $DATASETS; do
    if [ "$ds" = "specbench" ]; then NQ=$NQUERIES_SPECBENCH; else NQ=$NQUERIES_DEFAULT; fi

    for mode in baseline pipeline; do
        config="config/experiments/${mode}_50ms_${ds}.yaml"
        exp_name="${mode}_50ms_${ds}"

        echo "=== $mode $ds (target=$NQ queries) ==="
        kill_server
        start_server "$config"
        run_client "$config" "$mode" "${mode}_${ds}"
        wait_for_experiment "$mode $ds" "$RESULT_DIR/$exp_name" "$NQ"
    done
done

kill_server
echo "=== ALL DONE === [$(date '+%H:%M:%S')]"
