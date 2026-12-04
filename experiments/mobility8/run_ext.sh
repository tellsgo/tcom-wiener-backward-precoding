#!/usr/bin/env bash
# 2026-11-20: 4 more trajectories (seeds 51024105-108), all arms; old banks must stay identical
set -u; cd $(dirname $0); export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2; PY=$HOME/codex_work/pbp_cifar_cdl4/venv/bin/python
mkdir -p logs
$PY - <<'P' > logs/oldbank_hash_before.json
import hashlib,glob,json
print(json.dumps({p:hashlib.sha256(open(p,'rb').read()).hexdigest() for p in sorted(glob.glob('results/banks/MOB_*.npz'))}))
P
$PY src/run_jobs.py banks > logs/banks_ext.log 2>&1 || exit 2
$PY - <<'P' || exit 3
import hashlib,json
a=json.load(open('logs/oldbank_hash_before.json'))
for p,h in a.items(): assert hashlib.sha256(open(p,'rb').read()).hexdigest()==h,p
print('old banks unchanged:',len(a))
P
echo "$(date -u +%FT%TZ) start 3 workers on GPU0" >> logs/launcher.log
for k in 0 1 2; do $PY src/run_jobs.py work $k 3 0 & done; wait
echo "$(date -u +%FT%TZ) done: $(ls results/formal/*.json 2>/dev/null | grep -v partial | wc -l)/80" >> logs/launcher.log
