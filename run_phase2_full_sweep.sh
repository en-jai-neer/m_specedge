#!/bin/bash
# Full benchmark sweep for phase2 pipeline mode.
# Runs 6 benchmarks sequentially, restarts server per benchmark.
#
# Usage:
#   bash run_phase2_full_sweep.sh
#
# Output: each bench writes to result/demo/pipeline_50ms_phase2_<bench>/
# Summary appended to /tmp/phase2_sweep_summary.log
set -u
cd /net/netscratch/cahn45/specedge
SPECEDGE_DIR=$(pwd)
KINGPIN_JOB=129073
QUORRA_JOB=129075
RESULT_DIR=$SPECEDGE_DIR/result/demo
SUMMARY_LOG=/tmp/phase2_sweep_summary.log

# bench name → query count (from sample_req_cnt × stride sampling)
declare -A NQUERIES=(
    [specbench]=32
    [humaneval]=56
    [gsm8k]=56
    [ifeval]=56
    [mmlu_pro]=56
    [math500]=56
)

# bench name → source yaml (we copy + modify exp_name only)
declare -A SRC_YAML=(
    [specbench]=pipeline_50ms_specbench.yaml
    [humaneval]=pipeline_50ms_humaneval.yaml
    [gsm8k]=pipeline_50ms_gsm8k.yaml
    [ifeval]=pipeline_50ms_ifeval.yaml
    [mmlu_pro]=pipeline_50ms_mmlu_pro.yaml
    [math500]=pipeline_50ms_math500.yaml
)

BENCHES="specbench humaneval gsm8k ifeval mmlu_pro math500"

echo "=== Phase2 full sweep started at $(date) ===" | tee -a $SUMMARY_LOG

for BENCH in $BENCHES; do
    NQ=${NQUERIES[$BENCH]}
    SRC=${SRC_YAML[$BENCH]}
    EXP="pipeline_50ms_phase2_${BENCH}"
    PHASE2_YAML="config/experiments/${EXP}.yaml"

    echo "" | tee -a $SUMMARY_LOG
    echo "=== [$BENCH] start at $(date '+%H:%M:%S'), target=$NQ queries ===" | tee -a $SUMMARY_LOG

    # Generate phase2 yaml from source (only change exp_name)
    sed "s|exp_name: \"pipeline_50ms_${BENCH}\"|exp_name: \"${EXP}\"|" \
        "config/experiments/${SRC}" > "$PHASE2_YAML"

    # Verify exp_name actually changed (sed silent on miss)
    if ! grep -q "exp_name: \"${EXP}\"" "$PHASE2_YAML"; then
        echo "ERROR: exp_name not replaced in $PHASE2_YAML — check src yaml" | tee -a $SUMMARY_LOG
        cat "$PHASE2_YAML" | head -15 | tee -a $SUMMARY_LOG
        continue
    fi

    # Cleanup
    echo "[$(date '+%H:%M:%S')] killing leftover servers..." | tee -a $SUMMARY_LOG
    srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c \
        "pgrep -f batch_server | awk '{print \$1}' | xargs -r kill -9" 2>/dev/null
    sleep 8
    rm -f $RESULT_DIR/$EXP/client_0.jsonl $RESULT_DIR/$EXP/server.jsonl
    mkdir -p $RESULT_DIR/$EXP

    # Start server
    echo "[$(date '+%H:%M:%S')] starting server..." | tee -a $SUMMARY_LOG
    srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c \
        "cd $SPECEDGE_DIR && export LD_LIBRARY_PATH=/nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin/lib:\$LD_LIBRARY_PATH && SPECEDGE_SERVER_PORT=9000 /nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin/bin/python -O src/script/batch_server_pipeline.py --config $PHASE2_YAML" \
        > /tmp/phase2_${BENCH}_server.log 2>&1 &

    sleep 60
    READY=0
    for _ in $(seq 1 60); do
        if grep -q "Capturing graph for beam_size=53" "$RESULT_DIR/$EXP/server.log" 2>/dev/null; then
            echo "[$(date '+%H:%M:%S')] server ready" | tee -a $SUMMARY_LOG
            sleep 10
            READY=1
            break
        fi
        sleep 5
    done
    if [ $READY -eq 0 ]; then
        echo "[$BENCH] ERROR: server failed to ready within 5min, skipping" | tee -a $SUMMARY_LOG
        continue
    fi

    # Run client
    echo "[$(date '+%H:%M:%S')] starting client..." | tee -a $SUMMARY_LOG
    srun --jobid=$QUORRA_JOB --overlap --cpu-bind=none bash -c \
        "cd $SPECEDGE_DIR && source .venv/bin/activate && SPECEDGE_PIPELINED=1 SPECEDGE_USE_BREAK_DEPTH=1 SPECEDGE_USE_JITTER_CAP=1 python src/script/client_host.py --config $PHASE2_YAML" \
        > /tmp/phase2_${BENCH}_client.log 2>&1 &

    # Wait for completion (timeout: 30 min for safety)
    sleep 5
    DEADLINE=$(($(date +%s) + 1800))
    while [ $(date +%s) -lt $DEADLINE ]; do
        n=$(grep -c request_summary "$RESULT_DIR/$EXP/client_0.jsonl" 2>/dev/null || echo 0)
        n=${n:-0}
        if [ "$n" -ge "$NQ" ] 2>/dev/null; then
            echo "[$(date '+%H:%M:%S')] [$BENCH] DONE ($n/$NQ)" | tee -a $SUMMARY_LOG
            break
        fi
        sleep 15
    done

    if [ "$n" -lt "$NQ" ] 2>/dev/null; then
        echo "[$BENCH] WARN: incomplete ($n/$NQ) — continuing" | tee -a $SUMMARY_LOG
    fi

    # Give server a moment to flush
    sleep 5
    srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c \
        "pgrep -f batch_server | awk '{print \$1}' | xargs -r kill -9" 2>/dev/null

    # Per-bench summary
    if [ -f "$RESULT_DIR/$EXP/server.jsonl" ]; then
        ACTIONS=$(grep -o '"action": "[a-z_]*"' "$RESULT_DIR/$EXP/server.jsonl" | sort | uniq -c | tr '\n' ' ')
        EOS_HITS=$(grep -c "CHAIN_BREAK_EOS" "$RESULT_DIR/$EXP/server.log" 2>/dev/null || echo 0)
        echo "[$BENCH] actions: $ACTIONS  CHAIN_BREAK_EOS: $EOS_HITS" | tee -a $SUMMARY_LOG
    fi
done

echo "" | tee -a $SUMMARY_LOG
echo "=== Phase2 full sweep finished at $(date) ===" | tee -a $SUMMARY_LOG
