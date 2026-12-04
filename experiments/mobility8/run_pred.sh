#!/usr/bin/env bash
# wait for the ceiling arm, rebuild banks with the prediction-based arms, check old arrays unchanged, then run
set -u; cd $(dirname $0); PY=$HOME/codex_work/pbp_cifar_cdl4/venv/bin/python
until [ $(ls results/formal/MOB_*_ceiling.json 2>/dev/null | wc -l) -ge 4 ]; do sleep 60; done
rsync -a src_next/ src/ && cp configs_next/config.json configs/config.json && cp freeze_next.json freeze.json
rm -rf results/banks_v2 && mv results/banks results/banks_v2 && $PY src/run_jobs.py banks >/dev/null
$PY - <<'P' || exit 3
import numpy as np
for s in [51024101,51024102,51024103,51024104]:
    a=np.load(f"results/banks_v2/MOB_{s}.npz"); b=np.load(f"results/banks/MOB_{s}.npz")
    assert all(np.array_equal(a[k],b[k]) for k in a.files), s
print("old arrays identical")
P
bash run2.sh
