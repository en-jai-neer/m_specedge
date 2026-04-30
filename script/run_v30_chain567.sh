#!/bin/bash
KING_JOB=$1
QUORRA_JOB=$2
CONDA_PY="/nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin/bin/python"
LD_LIB="/nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin/lib"

for ds in gsm8k math500 specbench ifeval humaneval mmlu_pro; do
    config="config/v30_chain567_${ds}.yaml"
    exp="v30_chain567_${ds}"

    if [ -s "result/demo/${exp}/client_0.jsonl" ]; then
        echo "=== SKIP ${exp} ==="
        continue
    fi

    echo "=== START ${exp} ==="
    ssh kingpin1 "pkill -9 -f batch_server" 2>/dev/null
    sleep 3

    srun --jobid=$KING_JOB --overlap --cpu-bind=none bash -c "export LD_LIBRARY_PATH=${LD_LIB}:\$LD_LIBRARY_PATH && SPECEDGE_PIPELINED_SERVER=1 SPECEDGE_SERVER_PORT=9000 ${CONDA_PY} -O src/script/batch_server_pipeline.py --config ${config}" > /tmp/srv_${exp}.log 2>&1 &

    echo "  Waiting for server..."
    until grep -q "100%" /tmp/srv_${exp}.log 2>/dev/null; do sleep 3; done
    sleep 5
    echo "  Server ready"

    srun --jobid=$QUORRA_JOB --overlap --cpu-bind=none bash -c "source .venv/bin/activate && SPECEDGE_PIPELINED=1 SPECEDGE_PIPELINE_DEPTH=20 SPECEDGE_PREEMPT=1 SPECEDGE_BONUS_K=2 python src/script/client_host.py --config ${config}" > /tmp/cl_${exp}.log 2>&1

    if [ -s "result/demo/${exp}/client_0.jsonl" ]; then
        echo "  Result: OK"
    else
        echo "  Result: EMPTY"
    fi
done
echo "=== ALL DONE ==="
