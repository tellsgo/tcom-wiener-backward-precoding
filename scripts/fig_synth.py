"""Synthetic task on the 3GPP channels (single-column figure replacing table tab:3gpp of v29; cold-reader fixes 2026-11-22).
Left: full range. Right: zoom on 96-100 %. Ideal as a black tick, chance at 50 % (binary task).
Reads the 2026-11-20 synth-wiener summary (mean over 8 realizations), which carries every arm."""
import pathlib as _pl; ROOT = _pl.Path(__file__).resolve().parents[1]; from pathlib import Path
import pathlib

import json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from style import st, rc, clean
OUT = ROOT/'out'
SRC = ROOT/'results/synth_wiener/wiener_summary.json'
W = json.load(open(SRC))
cells = [('TDL_A', 'TDL-A, Jakes zero'), ('TDL_B', 'TDL-B, Jakes zero'), ('TDL_C', 'TDL-C, Jakes zero'), ('CDL_A_3', 'CDL-A, 3 km/h'), ('CDL_A_30', 'CDL-A, 30 km/h'),
         ('CDL_B_3', 'CDL-B, 3 km/h'), ('CDL_B_30', 'CDL-B, 30 km/h'), ('CDL_C_3', 'CDL-C, 3 km/h'), ('CDL_C_30', 'CDL-C, 30 km/h')]
ARMS = ['S0', 'scalar_stat', 'lap_stat', 'wait', 'procrustes_stat', 'wiener_stat']
rc()
fig, (ax, az) = plt.subplots(1, 2, figsize=(3.5, 3.1), sharey=True, gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.08))
n = len(cells)
for j, a in enumerate(ARMS):
    s = st(a); y = [n - 1 - i + (j - 2.5) * 0.12 for i in range(n)]
    x = [100 * W[c]['acc'][a] for c, _ in cells]
    for axx in (ax, az):
        axx.plot(x, y, s['marker'], color=s['color'], ms=6 if s['marker'] == '*' else 4, ls='none', label=s['name'] if axx is ax else None, zorder=3)
for axx in (ax, az):
    axx.plot([100 * W[c]['acc']['CSI'] for c, _ in cells], [n - 1 - i for i in range(n)], '|', color='k', ms=9, mew=1.2,
             label='Ideal' if axx is ax else None, zorder=2)
    axx.axhline(n - 3.5, color='0.6', lw=0.5)
    clean(axx); axx.grid(axis='y', visible=False)
ax.axvline(50, color='0.5', lw=0.6, ls=':', label='chance')
ax.set_yticks(range(n)); ax.set_yticklabels([lab for _, lab in cells][::-1]); ax.set_ylim(-0.6, n - 0.4)
ax.set_xlim(45, 101); az.set_xlim(96, 100)
ax.set_xticks([50, 60, 70, 80, 90])
fig.supxlabel('final test accuracy (%)', fontsize=8, y=0.02)
az.set_title('zoom', fontsize=7, color='0.35', pad=2)
fig.legend(ncol=4, loc='upper center', frameon=False, handletextpad=0.3, columnspacing=0.8, fontsize=6.5)
fig.subplots_adjust(left=0.28, right=0.98, top=0.82, bottom=0.13)
fig.savefig(OUT/'fig_synth.pdf'); fig.savefig(OUT/'fig_synth.png', dpi=300); print('saved')
