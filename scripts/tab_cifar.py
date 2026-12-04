"""CIFAR-10 split learning over the seven 3GPP channels: table tab:cifar and figure fig_cifar.
Mean final accuracy and mean epoch to 80% over the four formal seeds.
TDL, CDL-A 3 km/h, CDL-B 30 km/h: exp_t5 frozen per-seed summary (2026-10-24).
CDL-A 30, CDL-B 3, CDL-C 3, CDL-C 30 km/h: cifar-cdl4 run (2026-11-17), same code, config and seeds.
Proposed (Wiener, M = C00^{-1} C10): gpu-host-2 run 2026-11-20 on the original banks, same code and seeds (TDL zero: C10 = 0, falls back to no precoding).
R and P: mean over the four seeds of the bank statistics. Q: from the frozen bank C00, C10."""
import pathlib as _pl; ROOT = _pl.Path(__file__).resolve().parents[1]; from pathlib import Path
import pathlib

import csv, json, statistics
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r1=lambda x: str(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
r2=lambda x: str(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
OLD=ROOT/'results/cifar_static'
NEW=ROOT/'results/cifar_cdl4'
WIEN=ROOT/'results/cifar_static_wiener'
SEEDS=[51024101,51024102,51024103,51024104]
arms=['none','phase_stat','unitary_stat','wait','wiener_stat','CSI']
cells=[('TDL','TDL, first Jakes zero','TDL\nJakes zero'),('CDL_A_3','CDL-A, 3 km/h','CDL-A\n3 km/h'),('CDL_A_30','CDL-A, 30 km/h','CDL-A\n30 km/h'),
       ('CDL_B_3','CDL-B, 3 km/h','CDL-B\n3 km/h'),('CDL_B_30','CDL-B, 30 km/h','CDL-B\n30 km/h'),('CDL_C_3','CDL-C, 3 km/h','CDL-C\n3 km/h'),('CDL_C_30','CDL-C, 30 km/h','CDL-C\n30 km/h')]
old=[r for r in csv.DictReader(open(OLD/'per_seed_summary.csv')) if r['stage']=='formal']
def load(c,a):
    if a=='wiener_stat':
        if c=='TDL': return load(c,'none')
        rs=[json.load(open(WIEN/'formal'/f'{c}_{s}_{a}.json')) for s in SEEDS]
        return [100*r['final_acc'] for r in rs],[r['epoch80'] for r in rs],WIEN
    base=NEW if (NEW/'formal'/f'{c}_{SEEDS[0]}_{a}.json').exists() else OLD
    rs=[json.load(open(base/'formal'/f'{c}_{s}_{a}.json')) for s in SEEDS]
    if base==OLD:  # cross-check against the frozen summary
        o=sorted(float(r['final_acc_percent']) for r in old if r['cell']==c and r['arm']==a)
        assert o==sorted(100*r['final_acc'] for r in rs),(c,a)
    return [100*r['final_acc'] for r in rs],[r['epoch80'] for r in rs],base
data={}
for c,_,_ in cells:
    d={}
    for a in arms:
        acc,ep,b=load(c,a); d[a]=(statistics.mean(acc),None if None in ep else statistics.mean(ep),statistics.stdev(acc))
        if a=='unitary_stat': base=b
    st=[json.load(open(base/'banks'/f'{c}_{s}_stats.json'))['summary'] for s in SEEDS]
    data[c]=dict(arms=d,R=statistics.mean(s['R'] for s in st),P=statistics.mean(s['P'] for s in st))
out=[]
for c,lab,_ in cells:
    x=data[c]; R,P=(0.0,0.0) if c=='TDL' else (x['R'],x['P'])
    out.append(f"{lab} & {r2(R)} & {r2(P)} & "+" & ".join(r1(x['arms'][a][0]) for a in arms)+"\\\\")
    out.append(" & & & "+" & ".join('(--)' if x['arms'][a][1] is None else f"({r1(x['arms'][a][1])})" for a in arms)+"\\\\")
    if c=='TDL': out.append("\\midrule")
tab=r"""\begin{table*}[t]\centering
\caption{CIFAR-10 split learning with a ResNet-18 encoder on the 3GPP channels, 4-element terminal in broadside motion: ceilings $R$ and $P$ (mean over the 4 realizations), mean final test accuracy (\%) over 4 realizations, and in parentheses the mean epoch at which 80\% is first reached (-- if some realization does not reach it within 40 epochs)}\label{tab:cifar}
\footnotesize\setlength{\tabcolsep}{6pt}
\begin{tabular}{lcc|cccccc}\toprule
Channel & $R$ & $P$ & None & Phase & Unitary & Delay & Proposed & Ideal\\\midrule
"""+"\n".join(out)+r"""
\bottomrule
\end{tabular}
\end{table*}
"""
OUT=ROOT/'out'
(OUT/'tab_cifar.tex').write_text(tab); print(tab)
json.dump({c:dict(R=v['R'],P=v['P'],acc={a:v['arms'][a][0] for a in arms},epoch80={a:v['arms'][a][1] for a in arms}) for c,v in data.items()},open(OUT/'cifar7.json','w'),indent=1)
# figure: grouped bars, CSI as a dashed tick per channel
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times","DejaVu Serif"],"mathtext.fontset":"stix",
  "font.size":8,"axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7,"legend.fontsize":7,"pdf.fonttype":42,"ps.fonttype":42})
show=['none','phase_stat','wait','unitary_stat','wiener_stat']; names=['None','Phase only','Delay','Unitary','Proposed']
import sys as _s; _s.path.insert(0,str(Path(__file__).resolve().parent)); from style import st as _st
cols=[_st(a)['color'] for a in show]
fig,ax=plt.subplots(figsize=(7.0,2.45)); w=0.16
for i,(c,_,tick) in enumerate(cells):
    for j,a in enumerate(show):
        ax.bar(i+(j-2)*w,data[c]['arms'][a][0],w,yerr=data[c]['arms'][a][2],error_kw=dict(lw=0.6,capsize=1.2,ecolor='0.25'),color=cols[j],edgecolor='k',linewidth=0.3,label=names[j] if i==0 else None)
    ax.plot([i-2.5*w,i+2.5*w],[data[c]['arms']['CSI'][0]]*2,'k--',lw=0.8,label='Ideal' if i==0 else None)
ax.axhline(10,color='0.5',lw=0.6,ls=':',label='chance')
# Q per channel, noise-aware (sigma_b^2 = 0.0072), mean over the 4 banks; recomputed 2026-11-21: .68 .38 .79 .29 .66 .32
QV={'TDL':0.0,'CDL_A_3':0.68,'CDL_A_30':0.38,'CDL_B_3':0.79,'CDL_B_30':0.29,'CDL_C_3':0.66,'CDL_C_30':0.32}
f2=lambda x: f'{x:.2f}'
lab=lambda c,t: t+'\n'+(r'$R$ 0, $P$ 0, $Q$ 0' if c=='TDL' else f"$R$ {f2(data[c]['R'])}, $P$ {f2(data[c]['P'])}, $Q$ {f2(QV[c])}")
ax.set_xticks(range(len(cells))); ax.set_xticklabels([lab(c,t) for c,_,t in cells], fontsize=6.5); ax.set_ylim(0,104); ax.set_ylabel('final test accuracy (%),\nmean and std over 4 realizations',fontsize=7)
ax.set_xlim(-0.55,len(cells)-0.45)
ax.text(-0.012,-0.215,'ceilings:',transform=ax.transAxes,ha='right',va='center',fontsize=6.5)
ax.legend(ncol=7,loc='lower center',bbox_to_anchor=(0.5,1.0),frameon=False,handlelength=1.4,columnspacing=1.2)
for s in ['top','right']: ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.3); fig.savefig(OUT/'fig_cifar.pdf'); fig.savefig(OUT/'fig_cifar.png',dpi=300)
