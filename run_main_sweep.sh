#!/bin/bash
# Main sweep: Fixed BL d=9 + Pipeline (no-jitter only) for 5 datasets
# B+C is on hold per user; pn30 not needed.
# Pipeline already done for gsm8k/math500/humaneval (v33a/c/e); need ifeval/mmlu_pro.
# Fixed BL d=9 needed for all 5 datasets.

cd /net/netscratch/cahn45/specedge

KINGPIN_JOB=128471
QUORRA_JOB=128473
RESULT_DIR=/net/netscratch/cahn45/specedge/result/demo
NQUERIES=56
SPECEDGE_DIR=/net/netscratch/cahn45/specedge

kill_server() {
    echo "[$(date '+%H:%M:%S')] Killing server..."
    local pids=$(srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c "pgrep -f batch_server" 2>/dev/null)
    if [ -n "$pids" ]; then
        for pid in $pids; do
            srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c "kill -9 $pid" 2>/dev/null
        done
    fi
    sleep 5
}

start_server() {
    local config=$1
    echo "[$(date '+%H:%M:%S')] Starting server (config=$config)..."
    srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c \
        "cd $SPECEDGE_DIR && export LD_LIBRARY_PATH=/nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin/lib:\$LD_LIBRARY_PATH && SPECEDGE_SERVER_PORT=9000 /nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin/bin/python -O src/script/batch_server_pipeline.py --config config/$config" &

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

wait_for_experiment() {
    local name=$1
    local dir=$2
    echo "[$(date '+%H:%M:%S')] Waiting for $name ($NQUERIES queries)..."
    while true; do
        n=$(grep -c 'request_summary' "$dir/client_0.jsonl" 2>/dev/null | head -1)
        n=${n:-0}
        if [ "$n" -ge "$NQUERIES" ] 2>/dev/null; then
            echo "[$(date '+%H:%M:%S')] $name DONE ($n/$NQUERIES)"
            return 0
        fi
        sleep 20
    done
}

run_pipeline_client() {
    local config=$1
    local name=$2
    echo "[$(date '+%H:%M:%S')] Starting pipeline client $name..."
    srun --jobid=$QUORRA_JOB --overlap --cpu-bind=none bash -c \
        "cd $SPECEDGE_DIR && source .venv/bin/activate && SPECEDGE_PIPELINED=1 SPECEDGE_USE_BREAK_DEPTH=1 SPECEDGE_USE_JITTER_CAP=1 python src/script/client_host.py --config config/${config}.yaml" > /tmp/cl_${name}.log 2>&1 &
    sleep 5
}

run_bl_client() {
    local config=$1
    local name=$2
    echo "[$(date '+%H:%M:%S')] Starting BL client $name..."
    srun --jobid=$QUORRA_JOB --overlap --cpu-bind=none bash -c \
        "cd $SPECEDGE_DIR && source .venv/bin/activate && python src/script/client_host.py --config config/${config}.yaml" > /tmp/cl_${name}.log 2>&1 &
    sleep 5
}

# ============================================================
# Pipeline (no-jitter only): ifeval and mmlu_pro
# ============================================================
echo "=== Pipeline IFEval no-jitter ==="
kill_server
start_server "v33g_pipe_50ms_nojitter_ifeval.yaml"
run_pipeline_client "v33g_pipe_50ms_nojitter_ifeval" "v33g"
wait_for_experiment "v33g (ifeval, no-jitter)" "$RESULT_DIR/v33g_pipe_50ms_nojitter_ifeval"

echo "=== Pipeline MMLU-Pro no-jitter ==="
kill_server
start_server "v33i_pipe_50ms_nojitter_mmlu_pro.yaml"
run_pipeline_client "v33i_pipe_50ms_nojitter_mmlu_pro" "v33i"
wait_for_experiment "v33i (mmlu_pro, no-jitter)" "$RESULT_DIR/v33i_pipe_50ms_nojitter_mmlu_pro"

# ============================================================
# Fixed BL d=9 for 5 datasets (no-jitter)
# ============================================================
for ds in gsm8k math500 humaneval ifeval mmlu_pro specbench; do
  if [ "$ds" = "specbench" ]; then
    NQUERIES_LOCAL=32  # specbench: 8 sample × stride = 32
  else
    NQUERIES_LOCAL=56
  fi
  echo "=== Fixed BL d=9 $ds (target $NQUERIES_LOCAL queries) ==="
  kill_server
  start_server "bl_d9_50ms_${ds}.yaml"
  run_bl_client "bl_d9_50ms_${ds}" "bl_d9_${ds}"
  # inline wait with custom NQUERIES
  echo "[$(date '+%H:%M:%S')] Waiting for bl_d9 $ds ($NQUERIES_LOCAL queries)..."
  while true; do
    n=$(grep -c 'request_summary' "$RESULT_DIR/bl_d9_50ms_${ds}/client_0.jsonl" 2>/dev/null | head -1)
    n=${n:-0}
    if [ "$n" -ge "$NQUERIES_LOCAL" ] 2>/dev/null; then
      echo "[$(date '+%H:%M:%S')] bl_d9 $ds DONE ($n/$NQUERIES_LOCAL)"
      break
    fi
    sleep 20
  done
done

kill_server
echo "=== ALL DONE ==="
echo "[$(date '+%H:%M:%S')] Complete!"
