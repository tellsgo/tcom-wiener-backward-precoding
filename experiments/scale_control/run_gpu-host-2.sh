#!/usr/bin/env bash
# gpu-host-2 2026-11-21: scale/learning-rate control and measured gradient alignment for TCOM v29 blind review (JUDGED M2a, M1b).
# Seeds 51024109-116 (banks copied from 20261120_mobility_ext16, sha256-checked). 88 runs, 10 workers (5 per GPU).
set -u; cd "$(dirname "$0")"; PY=python3
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
mkdir -p logs results/e1 results/banks
$PY -c "import sys;sys.path.insert(0,'src');from common import freeze_check;freeze_check();print('freeze ok')" || exit 4
(cd results/banks && sha256sum -c ../../bank_sha.txt) > logs/bankcheck.log 2>&1 || exit 5
echo "$(date -u +%FT%TZ) start 10 workers" >> logs/launcher.log
for k in 0 1 2 3 4 5 6 7 8 9; do $PY src/run_e1.py jobs.txt $k 10 $((k%2)) & done; wait
echo "$(date -u +%FT%TZ) done $(ls results/e1/*.json | grep -v partial | wc -l)/88" >> logs/launcher.log
