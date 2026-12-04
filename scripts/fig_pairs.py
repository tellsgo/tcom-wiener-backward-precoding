"""Per-trajectory paired final accuracies under random mobility (TCOM v29, round-2 JUDGED M7.1; cold-reader fixes 2026-11-22).
x: baseline, y: proposed, one point per trajectory (16). Filled: exact statistics; hollow: both schemes with 64 estimated pilot pairs.
Reads figures/mobility.json (exact) and figures/scale_control.json (estimated, e2)."""
import pathlib as _pl; ROOT = _pl.Path(__file__).resolve().parents[1]; from pathlib import Path
import pathlib

import json; from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from style import st, rc, clean
OUT = ROOT/'out'
M = json.loads((OUT/'mobility.json').read_text())['summary']; S = json.loads((OUT/'scale_control.json').read_text())['runs']
rc()
fig, ax = plt.subplots(figsize=(3.5, 3.3))
w = M['wiener']['final_per_seed']; we = S['wiener_est64|lr0.05|spec|e2']['acc']
for base, est in [('unitary_stat', 'unitary_stat_est64'), ('pred_mf', 'pred_mf_est64')]:
    s = st(base)
    ax.plot(M[base]['final_per_seed'], w, s['marker'], ms=5, color=s['color'], alpha=0.8, ls='none', label=f"vs {s['name']}, exact")
    ax.plot(S[f'{est}|lr0.05|spec|e2']['acc'], we, s['marker'], ms=5, mfc='white', mec=s['color'], mew=1.0, alpha=0.9, ls='none',
            label=f"vs {s['name']}, both estimated")
lo, hi = 30, 92
ax.plot([lo, hi], [lo, hi], ':', color='0.4', lw=0.8); ax.text(36, 33, '$y=x$', fontsize=7, color='0.35', rotation=45, ha='center')
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
ax.set_xlabel('baseline final test accuracy (%)'); ax.set_ylabel('Proposed final test accuracy (%)')
ax.legend(frameon=False, loc='lower right', handletextpad=0.3)
clean(ax); fig.tight_layout(pad=0.3); fig.savefig(OUT/'fig_pairs.pdf'); fig.savefig(OUT/'fig_pairs.png', dpi=300); print('saved')
