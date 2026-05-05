#!/bin/bash
# V33 Fixed: restart server per dataset to fix cache_prefill bug
# GSM8K already done (v33a/v33b) — run remaining 4 datasets × {no-jitter, pn30}

KINGPIN_JOB=128471
QUORRA_JOB=128473
SERVER_PY=/nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin/lib/python3.12
RESULT_DIR=/net/netscratch/cahn45/specedge/result/demo
NQUERIES=56

kill_server() {
    echo "[$(date '+%H:%M:%S')] Killing server..."
    local pids=$(srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c "pgrep -f batch_server_pipeline" 2>/dev/null)
    if [ -n "$pids" ]; then
        for pid in $pids; do
            srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c "kill -9 $pid" 2>/dev/null
        done
    fi
    sleep 5
}

start_server() {
    local jitter_ms=$1
    local config=$2
    local jitter_args=""
    if [ "$jitter_ms" -gt 0 ]; then
        jitter_args="SPECEDGE_LATENCY_JITTER_MS=$jitter_ms SPECEDGE_LATENCY_JITTER_DIST=paretonormal"
    fi
    echo "[$(date '+%H:%M:%S')] Starting server (jitter=$jitter_ms, config=$config)..."
    srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c \
        "export LD_LIBRARY_PATH=/nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin/lib:\$LD_LIBRARY_PATH && SPECEDGE_SERVER_PORT=9000 $jitter_args /nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin/bin/python -O src/script/batch_server_pipeline.py --config config/$config" &

    echo "[$(date '+%H:%M:%S')] Waiting for model load..."
    while true; do
        mem=$(srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c "nvidia-smi --query-gpu=memory.used --format=csv,noheader" 2>/dev/null | tr -d ' ')
        mem_num=${mem%%M*}
        if [ "$mem_num" -gt 20000 ] 2>/dev/null; then
            echo "[$(date '+%H:%M:%S')] Server ready (GPU: $mem)"
            sleep 10
            return 0
        fi
        sleep 5
    done
}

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

# Each dataset: start server with correct config → run no-jitter → kill → start with jitter → run pn30 → kill

# ============================================================
# Math500
# ============================================================
echo "=== Math500 ==="
kill_server
start_server 0 "v33c_pipe_50ms_nojitter_math500.yaml"
run_client "v33c_pipe_50ms_nojitter_math500" "v33c"
wait_for_experiment "v33c (math500, no-jitter)" "$RESULT_DIR/v33c_pipe_50ms_nojitter_math500"

kill_server
start_server 30 "v33d_pipe_50ms_pn30_math500.yaml"
run_client "v33d_pipe_50ms_pn30_math500" "v33d"
wait_for_experiment "v33d (math500, pn30)" "$RESULT_DIR/v33d_pipe_50ms_pn30_math500"

# ============================================================
# HumanEval
# ============================================================
echo "=== HumanEval ==="
kill_server
start_server 0 "v33e_pipe_50ms_nojitter_humaneval.yaml"
run_client "v33e_pipe_50ms_nojitter_humaneval" "v33e"
wait_for_experiment "v33e (humaneval, no-jitter)" "$RESULT_DIR/v33e_pipe_50ms_nojitter_humaneval"

kill_server
start_server 30 "v33f_pipe_50ms_pn30_humaneval.yaml"
run_client "v33f_pipe_50ms_pn30_humaneval" "v33f"
wait_for_experiment "v33f (humaneval, pn30)" "$RESULT_DIR/v33f_pipe_50ms_pn30_humaneval"

# ============================================================
# IFEval
# ============================================================
echo "=== IFEval ==="
kill_server
start_server 0 "v33g_pipe_50ms_nojitter_ifeval.yaml"
run_client "v33g_pipe_50ms_nojitter_ifeval" "v33g"
wait_for_experiment "v33g (ifeval, no-jitter)" "$RESULT_DIR/v33g_pipe_50ms_nojitter_ifeval"

kill_server
start_server 30 "v33h_pipe_50ms_pn30_ifeval.yaml"
run_client "v33h_pipe_50ms_pn30_ifeval" "v33h"
wait_for_experiment "v33h (ifeval, pn30)" "$RESULT_DIR/v33h_pipe_50ms_pn30_ifeval"

# ============================================================
# MMLU-Pro
# ============================================================
echo "=== MMLU-Pro ==="
kill_server
start_server 0 "v33i_pipe_50ms_nojitter_mmlu_pro.yaml"
run_client "v33i_pipe_50ms_nojitter_mmlu_pro" "v33i"
wait_for_experiment "v33i (mmlu_pro, no-jitter)" "$RESULT_DIR/v33i_pipe_50ms_nojitter_mmlu_pro"

kill_server
start_server 30 "v33j_pipe_50ms_pn30_mmlu_pro.yaml"
run_client "v33j_pipe_50ms_pn30_mmlu_pro" "v33j"
wait_for_experiment "v33j (mmlu_pro, pn30)" "$RESULT_DIR/v33j_pipe_50ms_pn30_mmlu_pro"

kill_server
echo "=== ALL DONE ==="
echo "[$(date '+%H:%M:%S')] Complete!"
