#!/usr/bin/env bash
# RUN LIST: every result directory under results/ and the command that produced it.
# Training runs need a CUDA GPU, PyTorch and CIFAR-10 (python version and packages: experiments/*/freeze.json).
# Each experiment directory holds the exact code (src/), configuration (configs/config.json),
# SHA-256 freeze of code+config (freeze.json, checked by common.freeze_check before any run) and its launcher.
# The analysis steps (A*) run on a CPU from results/ in minutes: bash run_all.sh quick.
exit 0   # documentation of the run list; run the steps one by one

# ---------------------------------------------------------------- training (GPU)
# S1 CIFAR-10, seven static channels, five arms (None, Phase only, Unitary, Permutation, Delay, Ideal), seeds 51024101-104
#    -> results/cifar_static/ (formal/*.json final_acc, per_seed_summary.csv, banks/*_stats.json)
cd experiments/cifar_static && python src/bootstrap_host.py            # = for each cell/seed/arm: python src/train.py --stage formal --cell <CELL> --seed <SEED> --arm <ARM>
# S2 CIFAR-10, CDL-B/C and TDL-B/C cells added with the same code, seeds 51024101-104 -> results/cifar_cdl4/
cd experiments/cifar_cdl4 && bash wait_and_run.sh
# S3 CIFAR-10, Proposed (Wiener) arm on the original channel banks of S1/S2, 24 runs -> results/cifar_static_wiener/
cd experiments/cifar_static_wiener && bash run_gpu-host-2.sh
# S4 CIFAR-10 random mobility, seeds 51024101-108, ten arms -> results/mobility8/formal (+ banks/*_stats.json)
cd experiments/mobility8 && python src/run_jobs.py banks && python src/run_jobs.py formal && bash run_pred.sh && bash run_wien.sh
#    run_ext.sh: rerun of seed 51024105 on a second GPU host -> results/mobility8/results_gpu-host-2_ext8/xhost (GPU nondeterminism check)
# S5 CIFAR-10 random mobility, seeds 51024109-116, same code, ten arms -> results/mobility16/formal (merged into results/mobility8/formal)
cd experiments/mobility16 && bash run_gpu-host-2.sh
# S6 learning-rate / energy control (e1, seeds 109-116) and estimated statistics + best-phase delay (e2, seeds 101-116)
#    -> results/scale_control/e1, e2 (MOB_<seed>_<arm>_lr<lr>_<spec|frob>.json and .align.jsonl)
cd experiments/scale_control && bash run_gpu-host-2.sh && bash run_gpu-host-22.sh && bash run_gpu-host-23.sh
# S7 kappa of the stored precoders (needs the MOB2 channel banks written by S6, kept on the GPU host)
cd experiments/scale_control && python ../../scripts/kappa_bank_arms.py         # -> out/kappa_bank_arms.json (reference/ copy shipped)
# S8 synthetic task on 3GPP / isotropic / two-cluster fields: 23 cells, seven arms -> results/synth_cells/cells.csv
cd experiments/synth_cells && python src/experiment.py                # see REPRODUCE.md
# S9 synthetic task, Proposed (Wiener) arm added on the same cells -> results/synth_wiener/wiener_summary.json
cd experiments/synth_wiener && python src/addon_wiener.py && python src/summ_wiener.py
# S10 antenna permutations: exhaustive evaluation of all permutations, arrays of 7 and 9 antennas -> results/perm_g42/
cd experiments/perm_g42 && python src/experiment.py                   # see REPRODUCE.md

# ---------------------------------------------------------------- analysis (CPU) = run_all.sh quick
# A1 scripts/fig_mobility.py                          <- results/mobility8           -> out/mobility.json, fig_mobility
# A2 scripts/scale_control_summary.py               <- results/scale_control, S4   -> out/scale_control.json
# A3 scripts/scale_control_est_summary.py           <- results/scale_control/e2    -> out/scale_control_est.json
# A4 scripts/mobility_mismatch.py, mobility_alignment.py, mobility_svratio.py <- statistics only (code of S5) -> logs/*.log
# A5 scripts/tab_cifar.py                            <- S1, S2, S3                   -> out/tab_cifar.tex
# A6 scripts/threshold_sweep.py                      <- S8                           -> out/thresholds_sweep.json
# A7 scripts/counterexample_check.py                 <- closed form                  -> logs/counterexample_check.log
# A8 scripts/fig_mob_dense.py, fig_channels_dense.py, fig_mech_dense.py, fig_synth.py, fig_pairs.py -> out/*.pdf (Figs. 2-4)

# ---------------------------------------------------------------- earlier runs quoted in Sec. V-C (each folder keeps its own SPEC/REPRODUCE/VERDICT and code)
# S11 isotropic field, three-antenna array, d=0.383: trace correlation and P (statistics only, CPU)
cd legacy/iso_stats && python channel_scan.py                        # -> numerical_summary.json, channel_scan.csv (GATE_VERDICT.md sec. 5)
# S12 isotropic field near the zero, d=0.38/0.40/0.42: unitary vs phase-only with 64 pilots, 8 realizations -> legacy/iso_e4e6/E4/results, E6/results (REPORT.md)
cd legacy/iso_e4e6 && python setup.py && python analyze.py           # see README.md
# S13 per-antenna phase from the diagonal of a 64-pilot estimate of A -> legacy/iso_unitary_u3/U3/results/SUMMARY.csv (rows diagu_64)
cd legacy/iso_unitary_u3 && python analyze.py                       # see SPEC.md, U3/SPEC.md
# S14 narrow clusters at 35 degrees: uncorrected / phase-only / ideal -> legacy/narrow_clusters/PRIMARY_RESULTS.json (H2)
cd legacy/narrow_clusters && python analyze.py                       # see README.md
# S15 synthetic task, delay that waits for the largest |rho| with phase correction vs unitary, six CDL cases -> legacy/synth_bestdelay_t8/results/formal/*/summary.json
cd legacy/synth_bestdelay_t8 && cat REPRODUCE.md
