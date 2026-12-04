#!/usr/bin/env bash
# gpu-host-2: original banks copied server-side from 20261117_cdl4 and exp_t5, arrays checked against ref_hash.json; 24 Wiener jobs, 4 workers (2 per GPU)
set -u; cd "$(dirname "$0")"; PY=python3
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
mkdir -p logs results/banks
B=$WORK/pbp_tcom_cifar
cp -n $B/20261117_cdl4/results/banks/*.npz $B/20261117_cdl4/results/banks/*_stats.json results/banks/
for c in CDL_A_3 CDL_B_30; do for s in 51024101 51024102 51024103 51024104; do cp -n $B/20261024_095414_exp_t5/results/banks/${c}_$s.npz $B/20261024_095414_exp_t5/results/banks/${c}_${s}_stats.json results/banks/; done; done
$PY arrhash.py results/banks > logs/new_hash.json || exit 3
$PY - <<'P' || exit 4
import json
a=json.load(open('ref_hash.json'));b=json.load(open('logs/new_hash.json'))
for k in a:
    assert k in b and a[k]==b[k], k
print('banks identical to originals:',len(a))
P
for k in 0 1 2 3; do $PY src/run_jobs.py work $k 4 $((k%2)) & done; wait
echo "done $(ls results/formal/*.json 2>/dev/null | grep -v partial | wc -l)/24"
