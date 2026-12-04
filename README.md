# Statistical Precoding of Analog Backpropagation in Over-the-Air Split Learning Under Channel Aging

Code, per-run results and analysis scripts for the paper. A terminal that moves between the forward and the backward transmission of over-the-air split learning precodes its error signal from channel statistics; the paper derives the statistical objective, the ceilings of the constant-energy precoders and the Wiener precoder, and tests them on CIFAR-10 split learning under random mobility, on static 3GPP channels and on a synthetic task.

## Reproduce

```
python3 -m venv .venv && source .venv/bin/activate
pip install numpy scipy matplotlib
bash run_all.sh quick      # CPU, a few minutes: every summary, table and figure from results/, checked against reference/
```

`quick` regenerates the summary files of `reference/` into `out/` and prints PASS or FAIL for each. The training runs that produced `results/` are listed in `steps.sh` (one entry per result directory, CUDA GPU, PyTorch, CIFAR-10); each experiment directory holds its exact code, configuration and a SHA-256 freeze that the code checks before running.

## Paper items and their sources

| In the paper | Produced by | Result files |
|---|---|---|
| Fig. 2 (a)–(b), Sec. V-B random mobility: accuracies of all schemes, latency and multiplications, ceiling and threshold selection | `scripts/fig_mobility.py`, `scripts/fig_mob_dense.py` | `results/mobility8/formal/MOB_<seed>_<arm>.json` (16 trajectories), `banks/MOB_<seed>_stats.json` |
| Fig. 2 (c), Sec. V-B spread: per-trajectory pairs, t-interval and Wilcoxon tests | `scripts/fig_mobility.py` | as above, `out/mobility.json` |
| Fig. 2 (d), Sec. V-B learning rate, energy matching, measured cosine, estimated statistics, best-phase delay | `scripts/scale_control_summary.py`, `scripts/scale_control_est_summary.py` | `results/scale_control/e1`, `e2` |
| kappa of each precoder (Fig. 2 (d), Sec. V-B) | `scripts/kappa_bank_arms.py` (needs the channel banks, steps.sh S7) | `reference/kappa_bank_arms.json` |
| Sec. V-B mismatch of speed, heading and pilots; mean Q²; alignment | `scripts/mobility_mismatch.py`, `mobility_svratio.py`, `mobility_alignment.py` | statistics only |
| GPU rerun of one trajectory | — | `results/mobility8/results_gpu-host-2_ext8/xhost/` vs `results/mobility8/formal/` |
| Fig. 3, Sec. V-B static channels: seven channels, all schemes | `scripts/tab_cifar.py`, `scripts/fig_channels_dense.py` | `results/cifar_static`, `results/cifar_cdl4`, `results/cifar_static_wiener` |
| Fig. 4, Sec. V-C synthetic task: permutations, 3GPP cells, two-cluster dial, Wiener | `scripts/fig_mech_dense.py`, `scripts/fig_synth.py`, `scripts/threshold_sweep.py` | `results/perm_g42`, `results/synth_cells/cells.csv`, `results/synth_wiener/wiener_summary.json` |
| Sec. V-C isotropic field (trace correlation, P, unitary vs phase-only, per-antenna phase), narrow clusters, best-phase delay on the synthetic task | earlier runs, each with its own code and report | `legacy/iso_stats`, `legacy/iso_e4e6`, `legacy/iso_unitary_u3`, `legacy/narrow_clusters`, `legacy/synth_bestdelay_t8` (steps.sh S11–S15) |
| Sec. III-A two-antenna counterexample | `scripts/counterexample_check.py` | closed form |

## Data

CIFAR-10 (training set 50,000 images for training, test set 10,000 images for the reported accuracy). 3GPP TR 38.901 CDL/TDL parameters are in the code. Channel banks are regenerated from the seeds by the code of each experiment.

## Notes

- GPU training is not bit-reproducible across GPUs; `results/mobility8/results_gpu-host-2_ext8/xhost/` holds one trajectory rerun on a second GPU host. Everything downstream of `results/` is deterministic.

## License

Code: Apache-2.0 (see `LICENSE`). CIFAR-10 keeps its own terms.

## Citation

arXiv:2610.23137 (https://arxiv.org/abs/2610.23137). Journal reference to be added.

Code archive (v1.0): https://doi.org/10.5281/zenodo.24808286. All versions: https://doi.org/10.5281/zenodo.24808285.
