#!/usr/bin/env bash
# gpu-host-2 2026-11-21 batch 2 (JUDGED M3d, M5a): best-phase delay within 25 ms and statistics estimated from 64 pilot pairs.
# Builds MOB banks for seeds 101-104 (deterministic rebuild), copies 105-108 from ext8; builds MOB2 banks (H asserted identical);
# waits for batch 1 (launcher 'done') before training. 64 runs, 10 workers.
set -u; cd "$(dirname "$0")"; PY=python3
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
mkdir -p logs results/e2 results/banks
$PY -c "import sys;sys.path.insert(0,'src');from common import freeze_check;freeze_check();print('freeze ok')" || exit 4
cp -n $WORK/20261120_mobility_ext8/results/banks/MOB_5102410[5-8].npz results/banks/
$PY -c "
import sys;sys.path.insert(0,'src')
from common import R
from mobility import make_bank_mob
from mobility2 import make_bank_mob2
for s in range(51024101,51024105): print(make_bank_mob(s,R/'results'/'banks'),flush=True)
for s in range(51024101,51024117): print(make_bank_mob2(s,R/'results'/'banks',R/'results'/'banks'/f'MOB_{s}.npz'),flush=True)" > logs/banks2.log 2>&1 || exit 2
until grep -q ' done ' logs/launcher.log; do sleep 60; done
echo "$(date -u +%FT%TZ) start batch2 10 workers" >> logs/launcher2.log
for k in 0 1 2 3 4 5 6 7 8 9; do $PY src/run_e2.py jobs2.txt $k 10 $((k%2)) & done; wait
echo "$(date -u +%FT%TZ) done2 $(ls results/e2/*.json | grep -v partial | wc -l)/64" >> logs/launcher2.log
