"""CIFAR-10 split learning under random mobility (TCOM v29 main figure).

Reads the formal runs and per-segment statistics of
$WORK/2026-11-19/pbp-tcom-cifar-mobility/results (pulled from gpu-host-1) and writes
figures/fig_mobility.pdf/png and figures/mobility.json.
Cost per error-signal sample (U=8 channel uses, N_r=4): common phase N_r U = 32 complex
multiplications, unitary N_r^2 U = 128, none / sign-flip delay / permutation 0.
Latency: extra displacement of a delayed segment, (d'-d) lambda / v, averaged over updates.
"""
import pathlib as _pl; ROOT = _pl.Path(__file__).resolve().parents[1]; from pathlib import Path
import pathlib

import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

SRC = ROOT/'results/mobility8'
OUT = ROOT/'out'
ARMS = ['none', 'phase_stat', 'unitary_stat', 'wait', 'proposed', 'ceiling', 'pred_mf', 'pred_zf', 'wiener', 'CSI']
PLOT = ['none', 'phase_stat', 'wait', 'unitary_stat', 'pred_mf', 'wiener', 'CSI']
NAME = {'none': 'None', 'phase_stat': 'Phase only', 'unitary_stat': 'Unitary', 'wiener': 'Proposed', 'pred_mf': 'Matched', 'pred_zf': 'Inverse', 'wait': 'Delay',
        'proposed': 'Threshold selection', 'ceiling': 'Ceiling selection', 'CSI': 'Ideal'}
COL = {'none': '#9e9e9e', 'phase_stat': '#4a90c8', 'unitary_stat': '#9467bd', 'wiener': '#d62728', 'pred_mf': '#ff7f0e', 'pred_zf': '#7f7f7f', 'wait': '#2ca25f',
       'proposed': '#7f7f7f', 'ceiling': '#7f7f7f', 'CSI': '#000000'}
NR, U = 4, 8
MULT = {'phase': NR * U, 'unitary': NR * NR * U, 'unitary_fallback': NR * NR * U, 'wait': 0}

seeds = sorted({int(p.stem.split('_')[1]) for p in (SRC/'formal').glob('MOB_*_*.json') if 'partial' not in p.name})
runs = {}
for a in ARMS:
    for s in seeds:
        p = SRC/'formal'/f'MOB_{s}_{a}.json'
        if p.exists():
            runs.setdefault(a, {})[s] = json.loads(p.read_text())
ARMS = [a for a in ARMS if runs.get(a)]
full = [s for s in seeds if all(s in runs.get(a, {}) for a in ARMS if a != 'ceiling')]
print('complete seeds:', full)
if not full:
    sys.exit('no complete seed')


def cost(a, s):
    st = json.loads((SRC/'banks'/f'MOB_{s}_stats.json').read_text())['blocks']
    upd = np.array([b['updates'] for b in st], float)
    if a in ('none', 'CSI'):
        m = np.zeros(len(st)); lat = np.zeros(len(st)); ch = ['none'] * len(st)
    elif a == 'phase_stat':
        m = np.full(len(st), MULT['phase']); lat = np.zeros(len(st)); ch = ['phase'] * len(st)
    elif a in ('unitary_stat', 'wiener', 'pred_mf', 'pred_zf'):
        m = np.full(len(st), MULT['unitary']); lat = np.zeros(len(st)); ch = ['unitary'] * len(st)
    elif a == 'wait':
        ch = ['wait' if b['wait_d_lambda'] is not None else 'unitary_fallback' for b in st]
        m = np.array([MULT[c] for c in ch], float)
        lat = np.array([b['extra_wait_s'] or 0. for b in st])
    else:
        ch = [b[a] for b in st]
        m = np.array([MULT[c] for c in ch], float)
        lat = np.array([b['extra_wait_s'] if c == 'wait' else 0. for b, c in zip(st, ch)])
    share = {c: float(upd[[x == c for x in ch]].sum() / upd.sum()) for c in set(ch)}
    return float((m * upd).sum() / upd.sum()), float(1e3 * (lat * upd).sum() / upd.sum()), share


summary = {}
for a in ARMS:
    if not all(s in runs[a] for s in full):
        continue
    fin = [runs[a][s]['final_acc'] * 100 for s in full]
    curve = np.mean([[e['test_acc'] * 100 for e in runs[a][s]['epochs']] for s in full], 0)
    cs = [cost(a, s) for s in full]
    shares = {}
    for _, _, sh in cs:
        for k, v in sh.items():
            shares[k] = shares.get(k, 0) + v / len(cs)
    summary[a] = dict(final_mean=float(np.mean(fin)), final_per_seed=fin, best_mean=float(np.mean([max(e['test_acc'] for e in runs[a][s]['epochs']) * 100 for s in full])),
                      curve=curve.tolist(), mult_per_sample=float(np.mean([c[0] for c in cs])),
                      latency_ms=float(np.mean([c[1] for c in cs])), share=shares)
json.dump(dict(seeds=full, summary=summary), open(OUT/'mobility.json', 'w'), indent=1)
for a in summary:
    v = summary[a]
    print(f"{NAME[a]:14s} final {v['final_mean']:5.1f}  per seed {[round(x,1) for x in v['final_per_seed']]}  mult {v['mult_per_sample']:6.1f}  latency {v['latency_ms']:5.1f} ms  share {({k: round(x, 2) for k, x in v['share'].items()})}")

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.35), gridspec_kw=dict(width_ratios=[1.35, 1]))
ep = np.arange(1, 41)
for a in PLOT:
    ls = '--' if a == 'CSI' else '-'
    lw = 1.8 if a == 'wiener' else 1.0
    ax1.plot(ep, summary[a]['curve'], ls=ls, lw=lw, color=COL[a], label=NAME[a])
ax1.axhline(10, color='0.6', lw=0.5, ls=':')
ax1.set_xlabel('epoch'); ax1.set_ylabel('test accuracy (%)'); ax1.set_xlim(1, 40); ax1.set_ylim(0, 100)
ax1.legend(ncol=6, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=1.6, columnspacing=1.0)
ax1.set_title('(a)', loc='left', fontsize=8, pad=14)
# (b) accuracy against added latency, multiplications as label
OFF = {'wiener': (6, 5), 'unitary_stat': (6, -8)}
for a in PLOT:
    if a == 'CSI':
        continue
    v = summary[a]
    ax2.plot(v['latency_ms'], v['final_mean'], 'o' if a != 'wiener' else 's', ms=6 if a == 'wiener' else 5,
             color=COL[a], mec='white', mew=0.8, zorder=3)
    ax2.annotate(f"{NAME[a]}\n{v['mult_per_sample']:.0f} mult.", (v['latency_ms'], v['final_mean']),
                 textcoords='offset points', xytext=OFF.get(a, (6, -3)), fontsize=6.5, va='center')
ax2.axhline(summary['CSI']['final_mean'], color='k', ls='--', lw=0.8)
ax2.text(ax2.get_xlim()[1], summary['CSI']['final_mean'] + 1, 'Ideal', fontsize=6.5, ha='right', va='bottom')
ax2.set_ylim(10, 100); ax2.set_xlabel('added latency per exchange (ms)'); ax2.set_ylabel('final test accuracy (%)')
ax2.set_title('(b)', loc='left', fontsize=8, pad=14)
for ax in (ax1, ax2):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.4)
fig.tight_layout(pad=0.3)
fig.savefig(OUT/'fig_mobility.pdf'); fig.savefig(OUT/'fig_mobility.png', dpi=300)
print('wrote', OUT/'fig_mobility.pdf')

# single-column versions (TCOM shape: figures mostly column width): (a) curves, (b) accuracy vs latency
fa, a1 = plt.subplots(figsize=(3.5, 2.5))
for a in PLOT:
    a1.plot(ep, summary[a]['curve'], ls='--' if a == 'CSI' else '-', lw=1.8 if a == 'wiener' else 1.0, color=COL[a], label=NAME[a])
a1.axhline(10, color='0.6', lw=0.5, ls=':')
a1.set_xlabel('epoch'); a1.set_ylabel('test accuracy (%)'); a1.set_xlim(1, 40); a1.set_ylim(0, 100)
a1.legend(ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=1.6, columnspacing=1.0)
fb, a2 = plt.subplots(figsize=(3.5, 2.3))
OFF1 = {'wiener': (-6, 4), 'pred_mf': (-6, -3), 'unitary_stat': (-6, -2), 'wait': (-6, -3)}
for a in PLOT:
    if a == 'CSI':
        continue
    v = summary[a]
    a2.plot(v['latency_ms'], v['final_mean'], 'o' if a != 'wiener' else 's', ms=6 if a == 'wiener' else 5, color=COL[a], mec='white', mew=0.8, zorder=3)
    a2.annotate(f"{NAME[a]}, {v['mult_per_sample']:.0f} mult.", (v['latency_ms'], v['final_mean']), textcoords='offset points',
                xytext=OFF1.get(a, (6, -1)), fontsize=6.5, va='center', ha='right' if a in ('wait', 'wiener', 'pred_mf', 'unitary_stat') else 'left')
for a in ('ceiling', 'proposed'):
    if a in summary:
        v = summary[a]
        a2.plot(v['latency_ms'], v['final_mean'], 'D', ms=4, mfc='white', mec='0.35', mew=0.9, zorder=3)
        a2.annotate(f"{NAME[a]}, {v['mult_per_sample']:.0f} mult.", (v['latency_ms'], v['final_mean']), textcoords='offset points',
                    xytext=(6, -4 if a == 'proposed' else 4), fontsize=6.5, va='center', color='0.3')
SC = json.loads((OUT/'scale_control.json').read_text())
wb = SC['runs']['wait_best|lr0.05|spec|e2']
a2.plot(SC['delay_latency_ms'], wb['mean'], '^', ms=5, color=COL['wait'], mfc='white', mew=0.9, zorder=3)
a2.annotate(f"Delay, best phase, {MULT['phase']} mult.", (SC['delay_latency_ms'], wb['mean']), textcoords='offset points', xytext=(6, -1), fontsize=6.5, va='center')
a2.axhline(summary['CSI']['final_mean'], color='k', ls='--', lw=0.8)
a2.text(a2.get_xlim()[1], summary['CSI']['final_mean'] + 1, 'Ideal', fontsize=6.5, ha='right', va='bottom')
a2.set_ylim(10, 100); a2.set_xlim(-13, 27); a2.set_xticks([0, 5, 10, 15, 20, 25]); a2.set_xlabel('added latency per exchange (ms)'); a2.set_ylabel('final test accuracy (%)')
for f_, ax in ((fa, a1), (fb, a2)):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.4)
    f_.tight_layout(pad=0.3)
fa.savefig(OUT/'fig_mobility_a.pdf'); fa.savefig(OUT/'fig_mobility_a.png', dpi=300)
fb.savefig(OUT/'fig_mobility_b.pdf'); fb.savefig(OUT/'fig_mobility_b.png', dpi=300)
print('wrote single-column mobility figures')
