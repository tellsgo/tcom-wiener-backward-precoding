#!/usr/bin/env bash
# Wait until both GPUs on gpu-host-2 have no compute processes (two checks 3 min apart), then run 4 workers (2 per GPU).
set -u
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 TMPDIR=$PWD/tmp XDG_CACHE_HOME=$PWD/tmp/cache TORCH_HOME=$PWD/tmp/torch CUDA_CACHE_PATH=$PWD/tmp/cuda
mkdir -p tmp logs
PY=python3
idle(){ [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
echo "$(date -u +%FT%TZ) waiting for idle GPUs" | tee -a logs/launcher.log
while true; do
  if idle; then sleep 180; if idle; then break; fi; fi
  sleep 120
done
echo "$(date -u +%FT%TZ) GPUs idle, starting 4 workers" | tee -a logs/launcher.log
nvidia-smi >> logs/launcher.log
$PY src/run_jobs.py work 0 4 0 & $PY src/run_jobs.py work 1 4 1 & $PY src/run_jobs.py work 2 4 0 & $PY src/run_jobs.py work 3 4 1 &
wait
echo "$(date -u +%FT%TZ) all workers done; formal results: $(ls results/formal/*.json 2>/dev/null | wc -l)/80" | tee -a logs/launcher.log
