#!/bin/bash
# V33 Phase 2: pn30 jitter — 5 datasets
# Phase 1 (no-jitter) already complete

KINGPIN_JOB=128471
QUORRA_JOB=128473
SERVER_PY=/nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin/bin/python
RESULT_DIR=/net/netscratch/cahn45/specedge/result/demo
NQUERIES=56

wait_for_experiment() {
    local name=$1
    local dir=$2
    echo "[$(date '+%H:%M:%S')] Waiting for $name ($NQUERIES queries)..."
    while true; do
        n=$(grep -c 'request_summary' "$dir/client_0.jsonl" 2>/dev/null || echo 0)
        if [ "$n" -ge "$NQUERIES" ]; then
            echo "[$(date '+%H:%M:%S')] $name DONE ($n/$NQUERIES)"
            return 0
        fi
        sleep 20
    done
}

run_client() {
    local config=$1
    local name=$2
    echo "[$(date '+%H:%M:%S')] Starting client $name..."
    srun --jobid=$QUORRA_JOB --overlap --cpu-bind=none bash -c \
        "source .venv/bin/activate && SPECEDGE_PIPELINED=1 SPECEDGE_USE_BREAK_DEPTH=1 SPECEDGE_USE_JITTER_CAP=1 python src/script/client_host.py --config config/${config}.yaml" > /tmp/cl_${name}.log 2>&1 &
    sleep 5
}

echo "=== Phase 2: pn30 jitter ==="
echo "[$(date '+%H:%M:%S')] Starting pn30 server..."
srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c \
    "export LD_LIBRARY_PATH=/nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin/lib:\$LD_LIBRARY_PATH && SPECEDGE_SERVER_PORT=9000 SPECEDGE_LATENCY_JITTER_MS=30 SPECEDGE_LATENCY_JITTER_DIST=paretonormal $SERVER_PY -O src/script/batch_server_pipeline.py --config config/v33b_pipe_50ms_pn30_gsm8k.yaml" &

echo "[$(date '+%H:%M:%S')] Waiting for model load..."
while true; do
    mem=$(srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c "nvidia-smi --query-gpu=memory.used --format=csv,noheader" 2>/dev/null | tr -d ' ')
    mem_num=${mem%%M*}
    if [ "$mem_num" -gt 20000 ] 2>/dev/null; then
        echo "[$(date '+%H:%M:%S')] Server ready (GPU: $mem)"
        sleep 10
        break
    fi
    sleep 5
done

# GSM8K pn30
run_client "v33b_pipe_50ms_pn30_gsm8k" "v33b"
wait_for_experiment "v33b (gsm8k, pn30)" "$RESULT_DIR/v33b_pipe_50ms_pn30_gsm8k"

# Math500 pn30
run_client "v33d_pipe_50ms_pn30_math500" "v33d"
wait_for_experiment "v33d (math500, pn30)" "$RESULT_DIR/v33d_pipe_50ms_pn30_math500"

# HumanEval pn30
run_client "v33f_pipe_50ms_pn30_humaneval" "v33f"
wait_for_experiment "v33f (humaneval, pn30)" "$RESULT_DIR/v33f_pipe_50ms_pn30_humaneval"

# IFEval pn30
run_client "v33h_pipe_50ms_pn30_ifeval" "v33h"
wait_for_experiment "v33h (ifeval, pn30)" "$RESULT_DIR/v33h_pipe_50ms_pn30_ifeval"

# MMLU-Pro pn30
run_client "v33j_pipe_50ms_pn30_mmlu_pro" "v33j"
wait_for_experiment "v33j (mmlu_pro, pn30)" "$RESULT_DIR/v33j_pipe_50ms_pn30_mmlu_pro"

echo "=== PHASE 2 COMPLETE ==="
