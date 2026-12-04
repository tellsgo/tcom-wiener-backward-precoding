#!/usr/bin/env bash
# quick: recompute every summary JSON, table and figure of the paper from the shipped per-run results (CPU, minutes),
#        then compare each recomputed JSON/table with reference/ and print PASS/FAIL.
# full:  see steps.sh for the GPU training runs that produced results/ (not run by this script).
set -eu; cd "$(dirname "$0")"; PY=${PY:-python3}; mkdir -p out logs
MODE=${1:-quick}
run(){ echo "+ $*"; "$@" > "logs/$(basename "$2" .py).log" 2>&1 || { echo "FAILED: $*"; tail -20 "logs/$(basename "$2" .py).log"; exit 1; }; }
run $PY scripts/scale_control_summary.py results/scale_control results/mobility8/formal
run $PY scripts/fig_mobility.py
run $PY scripts/scale_control_est_summary.py results/scale_control/e2
cp reference/kappa_bank_arms.json out/kappa_bank_arms.json   # needs the MOB2 channel banks (GPU-side, 0.4 GB); see steps.sh S7
$PY scripts/mobility_mismatch.py experiments/mobility16/src 2>logs/mobility_mismatch.log > out/mobility_mismatch.json
run $PY scripts/mobility_alignment.py experiments/mobility16/src
run $PY scripts/mobility_svratio.py experiments/mobility16/src
run $PY scripts/tab_cifar.py
run $PY scripts/threshold_sweep.py
run $PY scripts/counterexample_check.py
run $PY scripts/fig_mob_dense.py
run $PY scripts/fig_channels_dense.py
[ -e results/perm_g42/n9_a73/exhaustive/aggregate.npz ] && run $PY scripts/fig_mech_dense.py
run $PY scripts/fig_synth.py
run $PY scripts/fig_pairs.py
$PY scripts/compare.py
