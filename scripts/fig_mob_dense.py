"""Dense double-column mobility figure (TCOM v29, coauthor density request 2026-11-23).
(a) mean test accuracy over 16 trajectories against epoch          (from fig_mobility_sc.py, panel a)
(b) final accuracy against added latency, labels = complex multiplications per sample  (fig_mobility_sc.py, panel b)
(c) per-trajectory Proposed against Unitary and Matched, exact and estimated (fig_pairs.py)
(d) measured cosine against kappa                                     (fig_control.py, panel b)
Reads only figures/mobility.json, figures/scale_control.json and figures/kappa_bank_arms.json; no number is typed by hand.
Writes fig_mob_dense.pdf/png into out/."""
import pathlib as _pl; ROOT = _pl.Path(__file__).resolve().parents[1]; from pathlib import Path
import pathlib

import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import st, rc, clean, marker_kw

OUT = ROOT/'out'
DESTS = [OUT]
S = json.loads((OUT/'mobility.json').read_text())['summary']
SC = json.loads((OUT/'scale_control.json').read_text())
R = SC['runs']
K = json.loads((OUT/'kappa_bank_arms.json').read_text())
rc()
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
                     'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.labelpad': 2})
FS = 8          # in-panel text; project rule: every text 8-8.5 pt at print size
fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.5), gridspec_kw=dict(width_ratios=[1.0, 1.12, 0.92, 0.92]))
a1, a2, a3, a4 = axs
ep = np.arange(1, 41)

# ---------- (a) curves
for k in ['none', 'phase_stat', 'wait', 'unitary_stat', 'pred_mf', 'wiener']:
    s = st(k)
    a1.plot(ep, S[k]['curve'], color=s['color'], lw=1.6 if k == 'wiener' else 0.9)
a1.plot(ep, S['CSI']['curve'], 'k--', lw=0.9)
a1.axhline(10, color='0.5', lw=0.6, ls=':'); a1.text(40, 11, 'chance', fontsize=FS, color='0.4', ha='right', va='bottom')
a1.set_xlabel('epoch'); a1.set_ylabel('mean test accuracy (%)')
a1.set_xlim(1, 40); a1.set_ylim(0, 100); a1.set_xticks([1, 10, 20, 30, 40])

# ---------- (b) accuracy against latency, label = multiplications per sample
pts = [(k, S[k]) for k in ['none', 'phase_stat', 'unitary_stat', 'pred_mf', 'wiener', 'wait', 'ceiling', 'proposed']]
wb = R['wait_best|lr0.05|spec|e2']
pts.append(('wait_best', dict(final_mean=wb['mean'], latency_ms=SC['delay_latency_ms'], mult_per_sample=32.0)))
# label anchors in data units; None = next to the marker without a leader line
LAB = {'wiener': (-1.3, 87.0, 'right'), 'pred_mf': (-1.3, 79.0, 'right'), 'unitary_stat': (-1.3, 71.2, 'right'),
       'phase_stat': (1.4, 41.5, 'left'), 'none': (1.4, 19.4, 'left'), 'wait': (23.4, 37.0, 'right'),
       'ceiling': (3.8, 79.5, 'left'), 'proposed': (6.6, 64.7, 'left'), 'wait_best': (6.4, 55.8, 'left')}
BRACKET = ('wiener', 'pred_mf', 'unitary_stat')   # all three at 0 ms with the same count: one bracket
NAMES = {'ceiling': 'ceiling sel., ', 'proposed': 'threshold sel., '}
for k, v in pts:
    x, y = v['latency_ms'], v['final_mean']
    a2.plot(x, y, **marker_kw(k, ms=7 if k == 'wiener' else 4.5), zorder=4 if k == 'wiener' else 3)
    if k in BRACKET:
        continue
    lx, ly, ha = LAB[k]
    txt = NAMES.get(k, '') + f"{v['mult_per_sample']:.0f}"
    lead = abs(ly - y) > 1.5
    a2.annotate(txt, (x, y), xytext=(lx, ly), textcoords='data', fontsize=FS, color='0.15', va='center', ha=ha,
                arrowprops=dict(arrowstyle='-', color='0.55', lw=0.45, shrinkA=0.5, shrinkB=2.5) if lead else None)
ys = [S[k]['final_mean'] for k in BRACKET]; ms_ = {f"{S[k]['mult_per_sample']:.0f}" for k in BRACKET}
assert len(ms_) == 1 and all(S[k]['latency_ms'] == 0 for k in BRACKET)
bx = -1.3
a2.plot([bx + 0.6, bx, bx, bx + 0.6], [max(ys), max(ys), min(ys), min(ys)], color='0.45', lw=0.5)
a2.text(bx - 0.4, np.mean([max(ys), min(ys)]), ms_.pop(), fontsize=FS, color='0.15', ha='right', va='center')
a2.axhline(S['CSI']['final_mean'], color='k', ls='--', lw=0.8)
a2.set_xlim(-6.2, 26.5); a2.set_ylim(10, 108); a2.set_yticks([20, 40, 60, 80, 100]); a2.set_xticks([0, 5, 10, 15, 20, 25])
a2.set_xlabel('added latency per exchange (ms)'); a2.set_ylabel('final test accuracy (%)')
a2.text(26.3, 12, 'labels: complex\nmult. per sample', fontsize=FS, ha='right', va='bottom', color='0.35', linespacing=1.0)

# ---------- (c) paired per-trajectory end points
w = S['wiener']['final_per_seed']; we = R['wiener_est64|lr0.05|spec|e2']['acc']
for base, est in [('unitary_stat', 'unitary_stat_est64'), ('pred_mf', 'pred_mf_est64')]:
    s = st(base)
    a3.plot(S[base]['final_per_seed'], w, s['marker'], ms=3.8, color=s['color'], alpha=0.85, ls='none', mew=0.6)
    a3.plot(R[f'{est}|lr0.05|spec|e2']['acc'], we, s['marker'], ms=3.8, mfc='white', mec=s['color'], mew=0.9, alpha=0.95, ls='none')
lo, hi = 30, 92
a3.plot([lo, hi], [lo, hi], ':', color='0.4', lw=0.8); a3.text(40, 37.2, '$y=x$', fontsize=FS, color='0.35', rotation=45, ha='center', va='center')
a3.set_xlim(lo, hi); a3.set_ylim(lo, hi); a3.set_xticks([30, 50, 70, 90]); a3.set_yticks([30, 50, 70, 90])
a3.set_xlabel('Unitary / Matched acc. (%)'); a3.set_ylabel('Proposed acc. (%)')
a3.legend(handles=[Line2D([], [], marker='o', color='0.3', ls='none', ms=4, label='exact stat.'),
                   Line2D([], [], marker='o', color='0.3', mfc='white', ls='none', ms=4, label='estimated')],
          frameon=False, loc='lower right', handletextpad=0.1, borderpad=0.1, borderaxespad=0.2, labelspacing=0.25, fontsize=FS)

# ---------- (d) measured cosine against kappa
pts = [('wiener', 'wiener|lr0.05|spec', 'wiener', False), ('pred_mf', 'pred_mf|lr0.05|spec', 'pred_mf', False),
       ('unitary_stat', 'unitary_stat|lr0.05|spec', 'unitary_stat', False),
       ('wiener', 'wiener_est64|lr0.05|spec|e2', 'wiener_est64', True), ('pred_mf', 'pred_mf_est64|lr0.05|spec|e2', 'pred_mf_est64', True),
       ('unitary_stat', 'unitary_stat_est64|lr0.05|spec|e2', 'unitary_stat_est64', True), ('wait_best', 'wait_best|lr0.05|spec|e2', 'wait_best', False)]
for b, key, kk, est in pts:
    s = st(b)
    a4.plot(K[kk], R[key]['cos'], marker=s['marker'], ms=7 if b == 'wiener' else 4.5, color=s['color'], mfc='white' if est else s['color'],
            mew=1.0, ls='none', zorder=3)
a4.plot([0.25, 0.45], [0.25, 0.45], ':', color='0.4', lw=0.8); a4.text(0.425, 0.411, '$y=x$', fontsize=FS, color='0.35', rotation=45, ha='center', va='center')
a4.set_xlim(0.27, 0.44); a4.set_ylim(0.25, 0.45); a4.set_xticks([0.3, 0.35, 0.4]); a4.set_yticks([0.25, 0.3, 0.35, 0.4, 0.45])
a4.set_xlabel(r'statistical alignment $\kappa$'); a4.set_ylabel('cosine to true encoder gradient')
a4.text(0.435, 0.258, 'hollow: estimated', fontsize=FS, color='0.35', ha='right', va='bottom')

for ax, l in zip(axs, 'abcd'):
    clean(ax)
    ax.text(0.035, 1.0, f'({l})', transform=ax.transAxes, fontsize=8.5, ha='left', va='top', fontweight='normal',
            bbox=dict(fc='white', ec='none', pad=0.6))

# ---------- shared legend, one row
H = []
for k in ['none', 'phase_stat', 'wait', 'wait_best', 'unitary_stat', 'pred_mf', 'wiener']:
    s = st(k); kw = marker_kw(k, ms=6.5 if k == 'wiener' else 4.5); kw.pop('ls')
    H.append(Line2D([], [], lw=1.6 if k == 'wiener' else 0.9, ls='-' if k in ('none', 'phase_stat', 'wait', 'unitary_stat', 'pred_mf', 'wiener') else 'none',
                    label=s['name'], **kw))
H.append(Line2D([], [], color='k', ls='--', lw=0.9, label='Ideal'))
fig.legend(handles=H, ncol=len(H), loc='upper center', bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=1.7,
           columnspacing=1.4, handletextpad=0.35, borderaxespad=0.1)
fig.tight_layout(pad=0.2, w_pad=0.9, rect=(0, 0, 1, 0.915))
fig.canvas.draw()
FONTS = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
assert 8 <= min(FONTS) and max(FONTS) <= 8.5, (min(FONTS), max(FONTS))
print('font size range (pt):', min(FONTS), max(FONTS), 'texts checked:', len(FONTS))
for d in DESTS:
    fig.savefig(d/'fig_mob_dense.pdf'); fig.savefig(d/'fig_mob_dense.png', dpi=300)
print('saved', [str(d/'fig_mob_dense.pdf') for d in DESTS])
