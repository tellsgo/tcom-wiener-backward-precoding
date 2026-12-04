"""Dense double-column mechanism figure on the synthetic task (TCOM v29, coauthor density request 2026-11-23).
Column 1: test accuracy against main term m(Pi) over all receive-antenna permutations (copied from fig_perm.py),
          (a) hexagonal 7-element array, (d) 3x3 square array, one shared log colour scale.
Columns 2, 3: two-cluster dial (copied from fig_dial.py), d = 0.383 and d = 1.0;
          (b), (c) P, R and G against cluster separation; (e), (f) final test accuracy against separation.
Reads the archived exhaustive results, the exp_t2 cell table and the 2026-11-20 synth-wiener summary; no number typed by hand.
Writes fig_mech_dense.pdf/png into out/."""
import pathlib as _pl; ROOT = _pl.Path(__file__).resolve().parents[1]; from pathlib import Path
import pathlib

import csv, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from style import st, rc, clean

OUT = ROOT/'out'
DESTS = [OUT]
PROOT = ROOT/'results/perm_g42'
DSRC = ROOT/'results/synth_cells/cells.csv'
WS = json.load(open(ROOT/'results/synth_wiener/wiener_summary.json'))

rc()
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
                     'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.labelpad': 2})
FS = 8          # project rule: every text 8-8.5 pt at print size
FW, FH = 7.16, 3.8
fig = plt.figure(figsize=(FW, FH))
L1, W1 = 0.44, 1.80
CB_L, CB_W = L1 + W1 + 0.06, 0.08
L2 = CB_L + CB_W + 0.92
WD = (FW - 0.05 - L2 - 0.12) / 2
L3 = L2 + WD + 0.12
BOT, HR, GAP = 0.34, 1.32, 0.40
TOP_Y = BOT + HR + GAP          # bottom of the top row
ax_ = lambda l, w, b, **kw: fig.add_axes([l / FW, b / FH, w / FW, HR / FH], **kw)
p_top, p_bot = ax_(L1, W1, TOP_Y), ax_(L1, W1, BOT)
e1 = ax_(L2, WD, BOT); e2 = ax_(L3, WD, BOT, sharey=e1)
c1 = ax_(L2, WD, TOP_Y, sharex=e1); c2 = ax_(L3, WD, TOP_Y, sharex=e2, sharey=c1)
cax = fig.add_axes([CB_L / FW, BOT / FH, CB_W / FW, (TOP_Y + HR - BOT) / FH])

# ---------------- column 1: permutations
cells = [(p_top, 'n7_a37', 'hexagonal\n7-element\narray'), (p_bot, 'n9_a37', 'square\n' + r'$3{\times}3$ array')]
hbs = []
for ax, c, title in cells:
    a = np.load(PROOT/c/'exhaustive/aggregate.npz'); z = np.load(PROOT/c/'assignments.npz')
    n = int(c[1]); s, acc = a['scores'] / n, 100 * a['mean_accuracy']   # tr C00 = number of elements (unit-power field)
    # colour = share of all n! permutations in the bin (%), so one colour scale serves both arrays
    hb = ax.hexbin(s, acc, C=np.full(len(s), 100.0 / len(s)), reduce_C_function=np.sum, gridsize=60, norm=LogNorm(), cmap='Greys',
                   mincnt=1, linewidths=0); hbs.append(hb)
    assert abs(hb.get_array().sum() - 100) < 1e-6
    for key in ['S0', 'heuristic', 'LAP']:
        i = int(z[key]); sty = st(key)
        if key == 'S0':   # grey cross with a white halo, readable on the dark bins
            ax.plot(s[i], acc[i], 'x', ms=6, color='white', mew=2.6, ls='none', zorder=5)
            ax.plot(s[i], acc[i], 'x', ms=6, color=sty['color'], mew=1.2, ls='none', zorder=6)
        else:
            ax.plot(s[i], acc[i], sty['marker'], ms=5.5, color=sty['color'], mec='k', mew=0.5, ls='none', zorder=5)
    ax.set_xlabel(r'main term $m(\Pi)$'); ax.set_ylabel('test accuracy (%)'); ax.set_ylim(40, 102)
    ax.text(0.03, 0.86, title, transform=ax.transAxes, fontsize=FS, ha='left', va='top', linespacing=1.1)
vmin = min(h.get_array().min() for h in hbs); vmax = max(h.get_array().max() for h in hbs)
for h in hbs:
    h.set_norm(LogNorm(vmin=vmin, vmax=vmax))
cb = fig.colorbar(hbs[1], cax=cax); cb.set_label('share of permutations per bin (%)', fontsize=FS); cb.ax.tick_params(labelsize=FS)

# ---------------- columns 2, 3: two-cluster dial
rows = [r for r in csv.DictReader(open(DSRC)) if r['cell'].startswith('A_')]
for j, (d, a, b) in enumerate([('0.383', c1, e1), ('1.0', c2, e2)]):
    sel = sorted([r for r in rows if r['cell'].startswith(f'A_d{d}_')], key=lambda r: float(r['cell'].split('_a')[1]))
    th = [float(r['cell'].split('_a')[1]) for r in sel]
    g = lambda k: [float(r[k]) for r in sel]
    a.plot(th, g('P'), '-', marker=st('unitary_stat')['marker'], c=st('unitary_stat')['color'], ms=3.5, lw=1, label='$P$ (Unitary)')
    a.plot(th, g('R'), '-', marker=st('phase_stat')['marker'], c=st('phase_stat')['color'], ms=3.5, lw=1, label='$R$ (Phase only)')
    a.plot(th, g('G'), '-.', c='0.25', lw=0.9, label='$G=P-R$')
    a.set_ylim(-0.03, 1.2); a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    b.axhline(50, color='0.5', lw=0.6, ls=':')
    b.plot(th, [100 * x for x in g('procrustes_stat_accuracy')], '-', marker=st('unitary_stat')['marker'], c=st('unitary_stat')['color'], ms=5, lw=1.4, zorder=2)
    b.plot(th, [100 * x for x in g('scalar_stat_accuracy')], '-', marker=st('phase_stat')['marker'], c=st('phase_stat')['color'], ms=3, lw=0.9, zorder=6)
    b.plot(th, [100 * x for x in g('lap_stat_accuracy')], '-', marker=st('lap_stat')['marker'], c=st('lap_stat')['color'], ms=3.5, lw=0.9, zorder=5)
    b.plot(th, [100 * x for x in g('CSI_accuracy')], 'k--', lw=1.0, zorder=7)
    b.plot(th, [100 * WS[r['cell']]['acc']['wiener_stat'] for r in sel], 'none', marker=st('wiener')['marker'], c=st('wiener')['color'], ms=6, ls='none', zorder=4)
    b.plot(th, [100 * x for x in g('S0_accuracy')], marker=st('none')['marker'], c=st('none')['color'], ms=4, ls='none', mew=1.0)
    b.set_ylim(40, 105); b.set_yticks([40, 50, 60, 70, 80, 90, 100]); b.set_xlabel('cluster separation (deg)'); b.set_xticks([0, 20, 40, 60])
    a.text(0.5, 1.03, f'$d={d}$ wavelengths', transform=a.transAxes, fontsize=FS + 0.5, ha='center', va='bottom')
    a.tick_params(axis='x', labelbottom=False)
c2.tick_params(axis='y', labelleft=False); e2.tick_params(axis='y', labelleft=False)
c1.set_ylabel('ceiling or gain'); e1.set_ylabel('final test accuracy (%)')
e2.text(60, 51, 'chance', fontsize=FS, color='0.4', ha='right', va='bottom')
c1.legend(frameon=False, loc='center left', bbox_to_anchor=(0.0, 0.42), fontsize=FS, handlelength=1.8, labelspacing=0.25, borderaxespad=0.2)
p_top.text(0.5, 1.03, r'all permutations, $d=0.383$, $37^\circ$', transform=p_top.transAxes, fontsize=FS + 0.5, ha='center', va='bottom')

for ax, l in zip([p_top, c1, c2, p_bot, e1, e2], 'abcdef'):
    clean(ax)
    ax.text(0.015, 0.985, f'({l})', transform=ax.transAxes, fontsize=8.5, ha='left', va='top', zorder=10)

# ---------------- shared legend
H = []
for k, lab in [('none', None), ('phase_stat', None), ('unitary_stat', None), ('lap_stat', None), ('heuristic', None), ('wiener', None)]:
    s = st(k)
    lined = k in ('phase_stat', 'unitary_stat', 'lap_stat')
    H.append(Line2D([], [], marker=s['marker'], color=s['color'], ls='-' if lined else 'none', lw=0.9, ms=6 if k == 'wiener' else 4.5,
                    mew=1.0 if k == 'none' else 0.6, label=s['name']))
H.append(Line2D([], [], color='k', ls='--', lw=1.0, label='Ideal'))
H.append(Line2D([], [], color='0.5', ls=':', lw=0.8, label='chance'))
fig.legend(handles=H, ncol=len(H), loc='upper center', bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=1.7,
           columnspacing=1.6, handletextpad=0.35, borderaxespad=0.15)
fig.canvas.draw()
FONTS = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
assert 8 <= min(FONTS) and max(FONTS) <= 8.5, (min(FONTS), max(FONTS))
print('font size range (pt):', min(FONTS), max(FONTS), 'texts checked:', len(FONTS))
for d in DESTS:
    fig.savefig(d/'fig_mech_dense.pdf'); fig.savefig(d/'fig_mech_dense.png', dpi=300)
print('saved', [str(d/'fig_mech_dense.pdf') for d in DESTS], 'colour range (%)', vmin, vmax)
