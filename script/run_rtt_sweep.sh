#!/bin/bash
KING_JOB=$1
QUORRA_JOB=$2
CONDA_PY="/nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin/bin/python"
LD_LIB="/nethome/cahn45/USERSCRATCH/miniconda3_jetson/envs/specedge_kingpin/lib"

for lat in 0 25 100; do
  for ds in gsm8k specbench; do
    for mode in bl pipe; do
      config="config/rtt_${mode}_${lat}ms_${ds}.yaml"
      exp="rtt_${mode}_${lat}ms_${ds}"

      if [ -s "result/demo/${exp}/client_0.jsonl" ]; then
        echo "=== SKIP ${exp} ==="
        continue
      fi

      echo "=== START ${exp} ==="
      ssh kingpin1 "pkill -9 -f batch_server" 2>/dev/null
      sleep 3

      if [ "$mode" = "pipe" ]; then
        SERVER_ENV="SPECEDGE_PIPELINED_SERVER=1 SPECEDGE_SERVER_PORT=9000"
        CLIENT_ENV="SPECEDGE_PIPELINED=1 SPECEDGE_PIPELINE_DEPTH=20 SPECEDGE_PREEMPT=1 SPECEDGE_BONUS_K=2"
      else
        SERVER_ENV="SPECEDGE_SERVER_PORT=9000"
        CLIENT_ENV=""
      fi

      srun --jobid=$KING_JOB --overlap --cpu-bind=none bash -c "export LD_LIBRARY_PATH=${LD_LIB}:\$LD_LIBRARY_PATH && ${SERVER_ENV} ${CONDA_PY} -O src/script/batch_server_pipeline.py --config ${config}" > /tmp/srv_${exp}.log 2>&1 &

      echo "  Waiting for server..."
      until grep -q "100%" /tmp/srv_${exp}.log 2>/dev/null; do sleep 3; done
      sleep 5
      echo "  Server ready"

      srun --jobid=$QUORRA_JOB --overlap --cpu-bind=none bash -c "source .venv/bin/activate && ${CLIENT_ENV} python src/script/client_host.py --config ${config}" > /tmp/cl_${exp}.log 2>&1

      if [ -s "result/demo/${exp}/client_0.jsonl" ]; then
        echo "  Result: OK"
      else
        echo "  Result: EMPTY"
      fi
    done
  done
done
echo "=== ALL DONE ==="
