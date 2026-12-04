"""Offline threshold sweep for the repair-selection rule (no new training).
Replays the rule of exp_t2/src/report.py lines 59-62 on the 23 cells of cells.csv
for a grid of (R0, G0), and sweeps the permutation threshold eta on S*/P.
Outputs figures/fig_thresholds.pdf/.png and figures/thresholds_sweep.json."""
import pathlib as _pl; ROOT = _pl.Path(__file__).resolve().parents[1]; from pathlib import Path
import pathlib

import csv, json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times","DejaVu Serif"],"mathtext.fontset":"stix",
  "font.size":8,"axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7,"pdf.fonttype":42,"ps.fonttype":42})
SRC=ROOT/'results/synth_cells/cells.csv'
OUT=ROOT/'out'
rows=list(csv.DictReader(open(SRC)))
def f(x): return float(x) if x not in ("",None) else None
cells=[]
for r in rows:
    two=r["cell"].startswith("A_")
    ces={"scalar":f(r["scalar_stat_ce"]),"unitary":f(r["procrustes_stat_ce"])}
    if not two: ces["wait"]=f(r["wait_ce"])
    cells.append(dict(id=r["cell"],two=two,R=f(r["R"]),G=f(r["G"]),SP=f(r["lap_over_P"]),ces=ces,
                      lap=f(r["lap_stat_ce"]),uni=f(r["procrustes_stat_ce"])))
def choose(c,r0,g0):
    if c["R"]>=r0: return "scalar"
    if c["G"]>=g0: return "unitary"
    return "scalar" if c["two"] else "wait"
elig=[c for c in cells if max(c["ces"].values())-min(c["ces"].values())>0.02]
def hits(r0,g0): return sum(c["ces"][choose(c,r0,g0)]<=min(c["ces"].values())+1e-12 for c in elig)
r0s=np.round(np.arange(0.05,0.96,0.05),2); g0s=np.round(np.arange(0.0,0.41,0.02),2)
H=np.array([[hits(r,g) for r in r0s] for g in g0s])
# eta sweep: among cells where S*/P >= eta, worst CE excess of permutation over unitary
etas=np.round(np.arange(0.5,1.001,0.05),2)
worst=[]; ncells=[]
for e in etas:
    sel=[c for c in cells if c["SP"] is not None and c["lap"] is not None and c["SP"]>=e]
    ncells.append(len(sel)); worst.append(max((c["lap"]-c["uni"] for c in sel),default=np.nan))
json.dump(dict(eligible=[c["id"] for c in elig],r0=r0s.tolist(),g0=g0s.tolist(),hits=H.tolist(),
  default_hits=hits(0.5,0.1),n_eligible=len(elig),eta=etas.tolist(),eta_cells=ncells,eta_worst_excess=worst),
  open(OUT/"thresholds_sweep.json","w"),indent=1)
fig,ax=plt.subplots(1,2,figsize=(7.0,2.3),gridspec_kw=dict(width_ratios=[1.25,1]))
im=ax[0].imshow(H,origin="lower",aspect="auto",cmap="Greys",vmin=0,vmax=len(elig),
  extent=[r0s[0]-0.025,r0s[-1]+0.025,g0s[0]-0.01,g0s[-1]+0.01])
ax[0].plot(0.5,0.1,"o",mfc="none",mec="#d62728",ms=6)
ax[0].set_xlabel(r"common-phase threshold $R_0$"); ax[0].set_ylabel(r"spatial-gain threshold $G_0$")
cb=fig.colorbar(im,ax=ax[0],pad=0.02); cb.set_label(f"best repair chosen (of {len(elig)})")
ax[1].plot(etas,worst,"-o",color="#1f77b4",ms=3)
ax[1].set_xlabel(r"permutation threshold $\eta$ on $S_\star/P$"); ax[1].set_ylabel("worst CE excess of permutation\nover unitary correction")
for e,n,w in zip(etas,ncells,worst):
    if not np.isnan(w): ax[1].annotate(str(n),(e,w),textcoords="offset points",xytext=(0,4),ha="center",fontsize=6)
fig.tight_layout(); fig.savefig(OUT/"fig_thresholds.pdf"); fig.savefig(OUT/"fig_thresholds.png",dpi=300)
print("default hits",hits(0.5,0.1),"/",len(elig)); print("hits range",H.min(),H.max())
print("eta",list(zip(etas.tolist(),ncells,[round(w,4) if w==w else None for w in worst])))
