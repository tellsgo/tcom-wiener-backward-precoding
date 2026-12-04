"""One style for every figure of the TCOM paper (cold-reader fixes, 2026-11-22).
Each scheme has one colour and one marker in every figure. Filled markers everywhere; hollow means only
"statistics estimated from pilot pairs". Elements that are not schemes use neutral black or grey lines."""
import matplotlib.pyplot as plt

SCHEME = {
    'none':        dict(name='None',              color='#9e9e9e', marker='x'),
    'phase':       dict(name='Phase only',        color='#4a90c8', marker='s'),
    'delay':       dict(name='Delay',             color='#2ca25f', marker='^'),
    'delay_best':  dict(name='Delay, best phase', color='#1b6e3c', marker='v'),
    'unitary':     dict(name='Unitary',           color='#9467bd', marker='o'),
    'matched':     dict(name='Matched',           color='#ff7f0e', marker='D'),
    'permutation': dict(name='Permutation',       color='#8c564b', marker='p'),
    'greedy':      dict(name='Greedy match',      color='#e377c2', marker='h'),
    'proposed':    dict(name='Proposed',          color='#d62728', marker='*'),
    'ceiling_sel': dict(name='Ceiling selection', color='#17becf', marker='P'),
    'thresh_sel':  dict(name='Threshold selection', color='#bcbd22', marker='X'),
    'ideal':       dict(name='Ideal',             color='#000000', marker=None),
}
# names used in the result files
ALIAS = {'none': 'none', 'phase_stat': 'phase', 'scalar_stat': 'phase', 'wait': 'delay', 'wait_best': 'delay_best',
         'unitary_stat': 'unitary', 'procrustes_stat': 'unitary', 'pred_mf': 'matched', 'lap_stat': 'permutation',
         'wiener': 'proposed', 'wiener_stat': 'proposed', 'ceiling': 'ceiling_sel', 'proposed': 'thresh_sel', 'CSI': 'ideal',
         'S0': 'none', 'heuristic': 'greedy', 'LAP': 'permutation'}
MS = {'*': 8}            # star reads small; other markers use the default size


def st(key):
    return SCHEME[ALIAS.get(key, key)]


def marker_kw(key, estimated=False, ms=5):
    s = st(key)
    size = MS.get(s['marker'], ms) if ms == 5 else ms
    return dict(marker=s['marker'], color=s['color'], ms=size, mfc='white' if estimated else s['color'], mec=s['color'],
                mew=1.1, ls='none')


def rc():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
                         "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "pdf.fonttype": 42, "ps.fonttype": 42})


def clean(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.grid(alpha=0.25, lw=0.4)
