
## 2026-11-20 8-trajectory extension (seeds 51024105-108)
- gpu-host-1 gtask cifar-mob-ext8-20261120b (3 workers, GPU0): finished wiener, pred_mf, unitary_stat for all 4 new seeds (12 runs, ~55 min each, rc 0). Dispatchers (run_jobs.py PIDs 2684057-9) stopped by explicit PID at gpu-host-1 11:36 after the authors said gpu-host-2 was idle; two phase_stat runs (106, 107) had just started and ended with them; their partial files on gpu-host-1 are not used.
- gpu-host-2 gtask cifar-mob-ext8-gpu-host-2-20261120 (hosting dir $WORK/20261024_095414_exp_t5/hosting/), run dir $WORK/20261120_mobility_ext8: remaining 28 runs (phase_stat, wait, none, CSI, proposed, ceiling, pred_zf x 4 seeds), 8 workers (4 per GPU) via src/run_subset.py; banks copied from gpu-host-1, sha256 checked (bank_sha_gpu-host-1.txt); freeze_check ok; venv pbp_img1 (torch 2.11.0+cu128).
- Cross-host check: xhost/ reruns seed 51024105 wiener and unitary_stat on gpu-host-2 (already run on gpu-host-1) to measure the host difference.
- Merge rule: seeds 105-108 arms wiener/pred_mf/unitary_stat from gpu-host-1, all other arms from gpu-host-2; xhost results kept apart.
