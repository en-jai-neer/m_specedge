#!/bin/bash
cd /net/netscratch/cahn45/specedge
SPECEDGE_DIR=$(pwd)
KINGPIN_JOB=129073
QUORRA_JOB=129075
RESULT_DIR=$SPECEDGE_DIR/result/demo
NQUERIES=5
CONFIG="config/experiments/pipeline_50ms_phase2_specbench.yaml"
EXP="pipeline_50ms_phase2_specbench"

echo "[$(date '+%H:%M:%S')] Killing leftover servers..."
srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c "pgrep -f batch_server | awk '{print \$1}' | xargs -r kill -9" 2>/dev/null
sleep 8

# Clear old results so progress check doesn't race against stale request_summary
rm -f $RESULT_DIR/$EXP/client_0.jsonl $RESULT_DIR/$EXP/server.jsonl
mkdir -p $RESULT_DIR/$EXP

echo "[$(date '+%H:%M:%S')] Starting server..."
srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c \
    "cd $SPECEDGE_DIR && export LD_LIBRARY_PATH=/nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin/lib:\$LD_LIBRARY_PATH && SPECEDGE_SERVER_PORT=9000 /nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin/bin/python -O src/script/batch_server_pipeline.py --config $CONFIG" &

# Wait for server graph capture done
sleep 60
while true; do
    if grep -q "Capturing graph for beam_size=53" "$RESULT_DIR/$EXP/server.log" 2>/dev/null; then
        echo "[$(date '+%H:%M:%S')] Server ready"
        sleep 10
        break
    fi
    sleep 5
done

echo "[$(date '+%H:%M:%S')] Starting client (phase2)..."
srun --jobid=$QUORRA_JOB --overlap --cpu-bind=none bash -c \
    "cd $SPECEDGE_DIR && source .venv/bin/activate && SPECEDGE_PIPELINED=1 SPECEDGE_USE_BREAK_DEPTH=1 SPECEDGE_USE_JITTER_CAP=1 python src/script/client_host.py --config $CONFIG" > /tmp/cl_phase2.log 2>&1 &

sleep 5
while true; do
    n=$(grep -c request_summary "$RESULT_DIR/$EXP/client_0.jsonl" 2>/dev/null | head -1)
    n=${n:-0}
    [ "$n" -ge "$NQUERIES" ] 2>/dev/null && {
        echo "[$(date '+%H:%M:%S')] DONE ($n/$NQUERIES)"
        break
    }
    sleep 10
done

sleep 3
srun --jobid=$KINGPIN_JOB --overlap --cpu-bind=none bash -c "pgrep -f batch_server | awk '{print \$1}' | xargs -r kill -9" 2>/dev/null
echo "[$(date '+%H:%M:%S')] All done"
