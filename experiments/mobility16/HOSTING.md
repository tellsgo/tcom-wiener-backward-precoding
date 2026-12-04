# Hosting: CIFAR-10 random mobility, trajectories 9-16 (TCOM v29, 2026-11-20)
- Why: cross-host rerun of seed 51024105 (gpu-host-1 vs gpu-host-2, same code/bank/seed) differs by 0.03 points for Wiener but 6.1 points for unitary (72.3 vs 66.2): run-to-run GPU nondeterminism is of the order of the per-trajectory spread, so the comparison needs more trajectories. the authors 11-20: gpu-host-2 fully idle.
- Run: gpu-host-2 $WORK/20261120_mobility_ext16, seeds 51024109-116, all 10 arms, 80 runs, 10 workers (5 per GPU), src/run_subset.py tags.txt.
- Code: identical to the 8-trajectory freeze (freeze.json hashes equal except configs/config.json, which only adds seeds; RNG is keyed by seed via SeedSequence spawn_key, so banks do not depend on the seed list).
- Banks: built on gpu-host-2. Check: MOB_51024105 rebuilt on gpu-host-2 vs gpu-host-1 copy: all precoders within 1.4e-14, H (complex64) within 2.5e-7 (float32 rounding).
- gtask: cifar-mob-ext16-gpu-host-2-20261120 failed at the bank check (exit 5, tolerance 1e-9 too strict for complex64, no training started); cifar-mob-ext16-gpu-host-2-20261120b relaunched with dtype-aware tolerance, started 12:24Z.
- Host RAM at start: 11 GB available (another user's OTFS eval also running).

## Result and reclaim (2026-11-20)
- gtask `cifar-mob-ext16-gpu-host-2-20261120b` succeeded: 12:24Z start, 14:08Z done, 80/80 rc 0 (events.jsonl).
- Pulled json/jsonl/log (no .pt) to `results_gpu-host-2/`; formal json for seeds 109–116 merged into `$WORK/2026-11-19/pbp-tcom-cifar-mobility/results/formal`; bank stats json copied to that `results/banks` (npz stay on gpu-host-2).
- Reclaim: no train.py processes on gpu-host-2, both GPUs 0% and 15 MiB. Weights (.pt) and npz banks remain at `$WORK/20261120_mobility_ext16`.
- 16-seed result: Wiener 79.3, unitary 71.2, matched 76.9, ceiling selection 77.3, threshold selection 64.7; Wiener>unitary 15/16, +8.0, Wilcoxon one-sided p=0.0013; Wiener vs matched 10/16, +2.3, p=0.21.
