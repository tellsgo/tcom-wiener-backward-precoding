#!/usr/bin/env bash
# gpu-host-1: banks copied from the original runs (gpu-host-2 cdl4, exp_t5); check arrays against gpu-host-2 banks (ref_hash.json), run 24 Wiener jobs with 6 workers on GPU 0
set -u; cd "$(dirname "$0")"; PY=$HOME/codex_work/pbp_cifar_cdl4/venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
mkdir -p logs results/banks
$PY arrhash.py results/banks > logs/new_hash.json || exit 3
$PY - <<'P' || exit 4
import json
a=json.load(open('ref_hash.json'));b=json.load(open('logs/new_hash.json'))
for k in a:
    assert k in b and a[k]==b[k], k
print('banks identical to gpu-host-2:',len(a))
P
for k in 0 1 2 3 4 5; do $PY src/run_jobs.py work $k 6 0 & done; wait
echo "done $(ls results/formal/*.json 2>/dev/null | grep -v partial | wc -l)/24"
