# Hosting record: CIFAR-10 split learning, 4 more CDL cells (TCOM v27, requested by the authors 2026-11-17)
- Host: gpu-host-2 (<host-ip>). Remote dir: $WORK/20261117_cdl4
- gtask name: cifar-cdl4-20261117 (state dir ~/.local/state/gth-tasks/cifar-cdl4-20261117). Started 2026-11-17T04:42Z.
- Launcher waits until both GPUs have no compute process (two checks 3 min apart), then runs 4 workers (2 per GPU). It does not touch other users' jobs (at start: two otfs5 cascade trainings).
- Env: $WORK/pbp_img1/venv (torch 2.11.0+cu128, numpy 2.5.2, scipy 1.18.1), same as exp_t5. Data: ~/data/cifar10_hf/cifar10.npz.
- Code: exp_t5 src copied unchanged except channels.py cell parsing (profile and speed parsed from the cell name; verified identical R, P, wait for CDL_A_3 seed 51024101) and new src/run_jobs.py. Profile C table from exp_t2 config (A and B identical to exp_t2). freeze.json regenerated.
- Jobs: cells CDL_A_30, CDL_B_3, CDL_C_3, CDL_C_30 x seeds 51024101-104 x arms none, phase_stat, unitary_stat, wait, CSI = 80 formal runs. Banks built on CPU before launch (all waits exist).
- Results: results/formal/<cell>_<seed>_<arm>.json; logs/<tag>.log; logs/events.jsonl; logs/launcher.log.
- gpu-host-1: a torch 2.11 venv was also prepared at ~/codex_work/pbp_cifar_cdl4/venv; not used.
