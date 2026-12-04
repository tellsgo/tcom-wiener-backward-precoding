#!/usr/bin/env bash
# gpu-host-2 2026-11-22 batch 3 (round-2 JUDGED M2.2): scale and learning-rate control for the 64-pair estimated-statistics precoders.
# Frobenius scaling for wiener_est64 and pred_mf_est64 on 16 trajectories; peak lr 0.025 and 0.1 for the three estimated arms on trajectories 9-16.
# 80 runs, 10 workers. Code unchanged (freeze.json).
set -u; cd "$(dirname "$0")"; PY=python3
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
$PY -c "import sys;sys.path.insert(0,'src');from common import freeze_check;freeze_check();print('freeze ok')" || exit 4
echo "$(date -u +%FT%TZ) start batch3 10 workers" >> logs/launcher3.log
for k in 0 1 2 3 4 5 6 7 8 9; do $PY src/run_e2.py jobs3.txt $k 10 $((k%2)) & done; wait
echo "$(date -u +%FT%TZ) done3" >> logs/launcher3.log
