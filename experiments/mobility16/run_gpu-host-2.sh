#!/usr/bin/env bash
# gpu-host-2 2026-11-20: 8 more trajectories (seeds 51024109-116), all 10 arms, 80 runs, 10 workers (5 per GPU). Same code as the 8-trajectory runs (freeze.json); config adds the seeds only.
set -u; cd "$(dirname "$0")"; PY=python3
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
mkdir -p logs results/formal results/banks
$PY -c "import sys;sys.path.insert(0,'src');from common import freeze_check;freeze_check();print('freeze ok')" || exit 4
$PY -c "
import sys;sys.path.insert(0,'src')
from common import R
from mobility import make_bank_mob
for s in range(51024109,51024117): print(make_bank_mob(s,R/'results'/'banks'),flush=True)" > logs/banks.log 2>&1 || exit 2
$PY -c "
import sys,numpy as np;sys.path.insert(0,'src')
from common import R
from mobility import make_bank_mob
p=make_bank_mob(51024105,R/'results'/'banks_check'); a=np.load(p); b=np.load('$WORK/20261120_mobility_ext8/results/banks/MOB_51024105.npz')
assert set(a.files)==set(b.files)
for k in a.files: tol=1e-6*max(1.0,np.abs(b[k]).max()) if b[k].dtype in (np.complex64,np.float32) else 1e-9; assert np.abs(a[k].astype(complex)-b[k].astype(complex)).max()<=tol,k
print('bank 51024105 rebuilt on gpu-host-2 matches gpu-host-1 (complex64 within 1e-6, else 1e-9):',a.files)" > logs/bankcheck.log 2>&1 || exit 5
echo "$(date -u +%FT%TZ) start 10 workers" >> logs/launcher.log
for k in 0 1 2 3 4 5 6 7 8 9; do $PY src/run_subset.py tags.txt $k 10 $((k%2)) & done; wait
echo "$(date -u +%FT%TZ) done $(ls results/formal/*.json | grep -v partial | wc -l)/80" >> logs/launcher.log
