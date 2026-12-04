"""Rebuild both figures solely from the accompanying CSV data."""
import pathlib,os,csv,json
R=pathlib.Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(R/'mpl_cache')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
def read(name):
    rows=list(csv.DictReader((R/name).open()))
    for r in rows:
        for k in ['d','noise_variance','ce']:r[k]=float(r[k])
        r['seed']=int(r['seed'])
    return rows
def ci(v):
    v=np.array(v);ix=np.random.default_rng(170999999).integers(0,8,(20000,8))
    return v.mean(),*np.quantile(v[ix].mean(1),[.025,.975])
rr=read('U3_data.csv');fig,axs=plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={'width_ratios':[1.4,1]})
ds=sorted({r['d'] for r in rr})
colors={'phase_64':'#a44a24','polar_64':'#167b9b','wpolar_64':'#164c73','diagu_64':'#b23368','shift':'#24905f','pinv_64':'#795eaa','CSI':'#555555'}
for m,c in colors.items():
    vals=[ci([r['ce'] for r in rr if r['method']==m and r['d']==d]) for d in ds]
    mean,lo,hi=np.array(vals).T
    axs[0].plot(ds,mean,'o-',label=m,color=c,lw=1.7,ms=4)
    axs[0].fill_between(ds,lo,hi,color=c,alpha=.1)
axs[0].axvspan(.38,.42,color='grey',alpha=.08)
axs[0].set(xlabel='Displacement d / wavelength',ylabel='Final test CE',title='U3: all six frozen displacements')
axs[0].legend(ncol=2,fontsize=8,frameon=False)
p=json.loads((R.parent/'U3/results/primary.json').read_text())
for j,k in enumerate(['U3a','U3b','U3c']):
    v=p[k];a,b=v['ci95'];axs[1].errorbar(v['mean'],j,xerr=[[v['mean']-a],[b-v['mean']]],fmt='o',color=['#164c73','#24905f','#b23368'][j],capsize=4)
    axs[1].scatter(v['per_seed'],np.full(8,j)+np.linspace(-.08,.08,8),s=12,color='grey',alpha=.6)
axs[1].axvline(0,c='grey',ls=':');axs[1].axvline(.02,c='black',ls='--',lw=1,label='0.02 threshold')
axs[1].set(yticks=[0,1,2],yticklabels=['a: wpolar - polar','b: phase - shift','c: phase - diagu'],xlabel='Paired CE difference',title='Near-zero: seed means + 95% CI')
axs[1].invert_yaxis();axs[1].legend(fontsize=8,loc='lower right',frameon=False)
fig.text(.5,.01,'n = 8 seeds; three near-zero displacements averaged within seed. Shift uses zero digital feedback.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(R/'U3.png');fig.savefig(R/'U3.pdf');plt.close(fig)

rr=read('U4_data.csv');fig,axs=plt.subplots(1,2,figsize=(11,4.6))
vs=[.0009,.01,.1]
for ax,sp in zip(axs,['broad','isotropic']):
    ss=sorted({r['seed'] for r in rr});ix={(r['seed'],r['noise_variance'],r['method']):r['ce'] for r in rr if r['spectrum']==sp}
    for m,c in [('pinv_lo','#b23368'),('pinv_64','#167b9b')]:
        values=np.array([[ix[s,v,m]-ix[s,v,'polar_64'] for s in ss] for v in vs])
        mean,lo,hi=np.array([ci(x) for x in values]).T
        ax.errorbar(vs,mean,yerr=[mean-lo,hi-mean],fmt='o-',capsize=4,label=m+' - polar_64',color=c,lw=2)
        if m=='pinv_lo':
            for j,s in enumerate(ss):
                ax.plot(vs,values[:,j],c=c,alpha=.2,lw=.8)
    ax.axhline(0,c='grey',ls=':',lw=1)
    ax.set_xscale('log');ax.set_xticks(vs,labels=['0.0009','0.01','0.1'])
    ax.set(xlabel='Reverse-noise variance',ylabel='Paired final CE difference',title=sp+(' / d = 0.5' if sp=='broad' else ' / d = 0.3'))
    ax.legend(fontsize=8,frameon=False)
    if sp=='isotropic':ax.text(.03,.80,'pinv_lo and pinv_64 coincide',transform=ax.transAxes,fontsize=9,color='#555555')
fig.text(.5,.01,'n = 8 paired seeds. Thin lines: pinv_lo seeds; bars: 95% CI. Clipped broad-spectrum seed retained.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(R/'U4.png');fig.savefig(R/'U4.pdf');plt.close(fig)
print('Rendered U3.png/pdf and U4.png/pdf')
