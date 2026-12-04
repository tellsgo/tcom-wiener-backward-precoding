"""Dense double-column figure for the 3GPP channels (TCOM v29, coauthor density request 2026-11-23).
(a) CIFAR-10, seven channel cases, horizontal dot plot: mean final accuracy over 4 realizations, std as thin error bars,
    Ideal as a tick, ceilings R, P, Q as a text column. Data loading copied from tab_cifar.py (same files, same seeds);
    Q values copied from tab_cifar.py's QV (number check 2026-11-21), R and P from the bank statistics as there.
(b), (c) synthetic task per 3GPP channel, full range and zoom, copied from fig_synth.py (2026-11-20 synth-wiener summary).
CDL rows share their vertical position across the three panels; the CIFAR TDL case sits in the middle of the TDL block.
Writes fig_channels_dense.pdf/png into out/."""
import pathlib as _pl; ROOT = _pl.Path(__file__).resolve().parents[1]; from pathlib import Path
import pathlib

import json, statistics
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory as blend
from style import st, rc, clean

OUT = ROOT/'out'
DESTS = [OUT]
# ---------------- CIFAR-10 data (tab_cifar.py)
OLD = ROOT/'results/cifar_static'
NEW = ROOT/'results/cifar_cdl4'
WIEN = ROOT/'results/cifar_static_wiener'
SEEDS = [51024101, 51024102, 51024103, 51024104]
CARMS = ['none', 'phase_stat', 'unitary_stat', 'wait', 'wiener_stat', 'CSI']


def load(c, a):
    if a == 'wiener_stat':
        if c == 'TDL':
            return load(c, 'none')   # C10 = 0: the proposed precoder falls back to no precoding
        return [100 * json.load(open(WIEN/'formal'/f'{c}_{s}_{a}.json'))['final_acc'] for s in SEEDS], WIEN
    base = NEW if (NEW/'formal'/f'{c}_{SEEDS[0]}_{a}.json').exists() else OLD
    return [100 * json.load(open(base/'formal'/f'{c}_{s}_{a}.json'))['final_acc'] for s in SEEDS], base


CD = {}
for c in ['TDL', 'CDL_A_3', 'CDL_A_30', 'CDL_B_3', 'CDL_B_30', 'CDL_C_3', 'CDL_C_30']:
    d = {}
    for a in CARMS:
        acc, b = load(c, a); d[a] = (statistics.mean(acc), statistics.stdev(acc))
        if a == 'unitary_stat':
            base = b
    sts = [json.load(open(base/'banks'/f'{c}_{s}_stats.json'))['summary'] for s in SEEDS]
    CD[c] = dict(arms=d, R=statistics.mean(s['R'] for s in sts), P=statistics.mean(s['P'] for s in sts))
# cross-check against cifar7.json written by tab_cifar.py
C7 = json.loads((OUT/'cifar7.json').read_text())
for c in CD:
    for a in CARMS:
        assert abs(C7[c]['acc'][a] - CD[c]['arms'][a][0]) < 1e-9, (c, a)
QV = {'TDL': 0.0, 'CDL_A_3': 0.68, 'CDL_A_30': 0.38, 'CDL_B_3': 0.79, 'CDL_B_30': 0.29, 'CDL_C_3': 0.66, 'CDL_C_30': 0.32}
# ---------------- synthetic data (fig_synth.py)
W = json.load(open(ROOT/'results/synth_wiener/wiener_summary.json'))
SARMS = ['S0', 'scalar_stat', 'lap_stat', 'wait', 'procrustes_stat', 'wiener_stat']

# rows: shared vertical positions
YS = {'TDL_A': 8, 'TDL_B': 7, 'TDL_C': 6, 'CDL_A_3': 5, 'CDL_A_30': 4, 'CDL_B_3': 3, 'CDL_B_30': 2, 'CDL_C_3': 1, 'CDL_C_30': 0}
YC = dict(YS, TDL=7)
ROWLAB = {'TDL': 'TDL, Jakes zero', 'CDL_A_3': 'CDL-A, 3 km/h', 'CDL_A_30': 'CDL-A, 30 km/h', 'CDL_B_3': 'CDL-B, 3 km/h',
          'CDL_B_30': 'CDL-B, 30 km/h', 'CDL_C_3': 'CDL-C, 3 km/h', 'CDL_C_30': 'CDL-C, 30 km/h'}
SYN_TDL = {'TDL_A': 'TDL-A', 'TDL_B': 'TDL-B', 'TDL_C': 'TDL-C'}

rc()
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
                     'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.labelpad': 2})
FS = 8          # project rule: every text 8-8.5 pt at print size
FW, FH = 7.16, 2.85
fig = plt.figure(figsize=(FW, FH))
bot, top = 0.36, FH - 0.40
L_A, W_A = 1.70, 2.17
L_B, W_B = L_A + W_A + 0.45, 1.70
L_C, W_C = L_B + W_B + 0.09, FW - (L_B + W_B + 0.09) - 0.12
box = lambda l, w: [l / FW, bot / FH, w / FW, (top - bot) / FH]
ax = fig.add_axes(box(L_A, W_A)); bx = fig.add_axes(box(L_B, W_B), sharey=ax); cx = fig.add_axes(box(L_C, W_C), sharey=ax)
YLIM = (-0.6, 8.6)

# ---------------- (a) CIFAR-10
show = ['none', 'phase_stat', 'wait', 'unitary_stat', 'wiener_stat']
for j, a in enumerate(show):
    s = st(a)
    for c in CD:
        m, sd = CD[c]['arms'][a]
        y = YC[c] + (j - 2) * 0.15
        ax.errorbar(m, y, xerr=sd, fmt='none', ecolor=s['color'], elinewidth=0.6, capsize=1.2, capthick=0.6, zorder=2)
        ax.plot(m, y, s['marker'], color=s['color'], ms=6 if s['marker'] == '*' else 3.6, mew=1.0 if s['marker'] == 'x' else 0.6, ls='none', zorder=3)
ax.plot([CD[c]['arms']['CSI'][0] for c in CD], [YC[c] for c in CD], '|', color='k', ms=10, mew=1.2, zorder=1)
ax.axvline(10, color='0.5', lw=0.6, ls=':')
ax.set_xlim(0, 100); ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_yticks([YC[c] for c in CD]); ax.set_yticklabels([ROWLAB[c] for c in CD])
ax.tick_params(axis='y', length=0, pad=0.86 * 72)
ax.set_ylim(*YLIM)
ax.set_xlabel('final test accuracy (%)')
# ceilings column (values as printed in the former fig_cifar labels)
f2 = lambda x: f'{x:.2f}'
tr = blend(ax.transAxes, ax.transData)
CX = [-o / W_A for o in (0.68, 0.43, 0.18)]   # column centres, inches left of the axis -> axes fraction
for c in CD:
    vals = ['0', '0', '0'] if c == 'TDL' else [f2(CD[c]['R']), f2(CD[c]['P']), f2(QV[c])]
    for x, v in zip(CX, vals):
        ax.text(x, YC[c], v, transform=tr, fontsize=FS, ha='center', va='center', clip_on=False)
for x, h in zip(CX, ['$R$', '$P$', '$Q$']):
    ax.text(x, 8.1, h, transform=tr, fontsize=FS + 0.5, ha='center', va='center', clip_on=False)
ax.text((CX[0] + CX[-1]) / 2, 8.55, 'ceilings', transform=tr, fontsize=FS, ha='center', va='bottom', color='0.35', clip_on=False)

# ---------------- (b), (c) synthetic task
cells = list(YS)
for j, a in enumerate(SARMS):
    s = st(a)
    y = [YS[c] + (j - 2.5) * 0.12 for c in cells]
    x = [100 * W[c]['acc'][a] for c in cells]
    for axx in (bx, cx):
        axx.plot(x, y, s['marker'], color=s['color'], ms=6 if s['marker'] == '*' else 3.6, mew=1.0 if s['marker'] == 'x' else 0.6, ls='none', zorder=3)
for axx in (bx, cx):
    axx.plot([100 * W[c]['acc']['CSI'] for c in cells], [YS[c] for c in cells], '|', color='k', ms=10, mew=1.2, zorder=2)
bx.axvline(50, color='0.5', lw=0.6, ls=':')
bx.set_xlim(45, 101); bx.set_xticks([50, 60, 70, 80, 90]); cx.set_xlim(96, 100); cx.set_xticks([96, 97, 98, 99, 100])
bx.tick_params(axis='y', length=0)
cx.tick_params(axis='y', length=0, labelleft=False)
fig.text((L_B + (L_C + W_C)) / 2 / FW, 0.02, 'final test accuracy (%)', ha='center', va='bottom', fontsize=FS)
# y tick labels of (b): only the synthetic TDL rows (CDL rows are labelled at the left of (a))
for c, lab in SYN_TDL.items():
    bx.text(-0.025, YS[c], lab, transform=blend(bx.transAxes, bx.transData), fontsize=FS, ha='right', va='center', clip_on=False)
bx.tick_params(axis="y", labelleft=False)

for axx, l, t in ((ax, 'a', 'CIFAR-10'), (bx, 'b', 'synthetic task'), (cx, 'c', 'zoom')):
    clean(axx); axx.grid(axis='y', visible=False)
    axx.axhline(5.5, color='0.6', lw=0.5)
    axx.text(0.0, 1.015, f'({l}) ' + t, transform=axx.transAxes, fontsize=FS + 0.5, ha='left', va='bottom')

# ---------------- shared legend
H = []
for k in ['none', 'phase_stat', 'wait', 'unitary_stat', 'lap_stat', 'wiener_stat']:
    s = st(k)
    H.append(Line2D([], [], marker=s['marker'], color=s['color'], ls='none', ms=6 if s['marker'] == '*' else 4, label=s['name']))
H.append(Line2D([], [], marker='|', color='k', ls='none', ms=8, mew=1.2, label='Ideal'))
H.append(Line2D([], [], color='0.5', ls=':', lw=0.8, label='chance'))
fig.legend(handles=H, ncol=len(H), loc='upper center', bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=1.5,
           columnspacing=1.6, handletextpad=0.3, borderaxespad=0.15)
fig.canvas.draw()
FONTS = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
assert 8 <= min(FONTS) and max(FONTS) <= 8.5, (min(FONTS), max(FONTS))
print('font size range (pt):', min(FONTS), max(FONTS), 'texts checked:', len(FONTS))
for d in DESTS:
    fig.savefig(d/'fig_channels_dense.pdf'); fig.savefig(d/'fig_channels_dense.png', dpi=300)
print('saved', [str(d/'fig_channels_dense.pdf') for d in DESTS])
