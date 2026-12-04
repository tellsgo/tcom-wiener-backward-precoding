"""Render evidence from retained CSV/JSON; no training or selection."""
from pathlib import Path
import os,csv,json
R=Path(__file__).resolve().parents[1];os.environ['MPLCONFIGDIR']=str(R/'figures/mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
def j(path):return json.loads((R/path).read_text())
def finish(fig,name):
 fig.savefig(R/'figures'/f'{name}_evidence.png',bbox_inches='tight');fig.savefig(R/'figures'/f'{name}_evidence.pdf',bbox_inches='tight');plt.close(fig)
p=j('E4/results/primary.json')['spatial'];data=list(csv.DictReader((R/'figures/E4_data.csv').open()))
fig,axes=plt.subplots(1,3,figsize=(14.5,4.8),gridspec_kw={'width_ratios':[1.7,1.1,1.15]});ax=axes[0]
colors={'phase_64':'#a44532','scalar_oracle':'#b28b23','pinv_64':'#477cad','polar_64':'#087f6b','polar_oracle':'#6d58a2','CSI':'#666666'}
for m in colors:
 dd=sorted([x for x in data if x['method']==m and float(x['d'])!=.6098349456332522],key=lambda x:float(x['d']));x=[float(r['d']) for r in dd];y=np.array([float(r['ce_mean']) for r in dd]);lo=np.array([float(r['ce_lower']) for r in dd]);hi=np.array([float(r['ce_upper']) for r in dd])
 ax.plot(x,y,'o-',label=m,color=colors[m],markersize=4);ax.fill_between(x,lo,hi,color=colors[m],alpha=.08)
ax.axvspan(.375,.425,color='#d9e5e0',alpha=.5);ax.set(xlabel='Displacement / wavelength',ylabel='Final test CE (lower is better)',title='E4: near-zero versus reference');ax.legend(fontsize=8,loc='upper right');ax.set_xticks([.38,.42,.55,.7]);ax.grid(axis='y',alpha=.2)
ax=axes[1]
for i,(m,s) in enumerate(j('E4/results/primary.json')['gaps'].items()):
 y=s['mean'];lo,hi=s['ci95'];ax.errorbar(y,i,xerr=[[y-lo],[hi-y]],fmt='o',capsize=4,color=['#b28b23','#477cad','#087f6b'][i])
ax.axvline(0,color='.6',lw=1);ax.axvline(.126,color='#a44532',linestyle='--',label='M1 limit = 0.126');ax.set_yticks(range(3),['scalar oracle','pinv oracle','polar oracle']);ax.set(xlabel='Near - reference CE',title='M1: oracle gap');ax.legend(fontsize=8,loc='best');ax.grid(axis='x',alpha=.2)
ax=axes[2]
for i,k in enumerate(['polar','pinv']):
 s=p[k]['M3_difference'];y=s['mean'];lo,hi=s['ci95'];ax.errorbar(y,i,xerr=[[y-lo],[hi-y]],fmt='o',capsize=4,color=['#087f6b','#477cad'][i])
ax.axvline(0,color='.6',lw=1);ax.axvline(.02,color='#a44532',ls='--',label='NI margin = 0.02');ax.set_yticks([0,1],['polar_64 (primary)','pinv_64 (secondary)']);ax.set(xlabel='Immediate near-zero - delayed CE',title='M3: no extra waiting');ax.legend(fontsize=8,loc='upper left');ax.set_ylim(-.5,1.65);ax.grid(axis='x',alpha=.2)
fig.suptitle('Spatial correction removes the scalar near-zero penalty in this frozen model',fontsize=13,y=1.02)
fig.text(.01,-.025,'8 independent seeds; within-seed geometry averages; 20,000 paired bootstrap replicates; 95% intervals.\nM2 primary phase - polar improvement: 0.27615 [0.25317, 0.30478]. Matrix sharing costs an extra 288 bits.',fontsize=9)
fig.tight_layout();finish(fig,'E4')
# E6 evidence includes Adam comparator on exactly the same geometry set (different seed panel).
data=list(csv.DictReader((R/'figures/E6_data.csv').open()));fig,axes=plt.subplots(1,2,figsize=(13,7.5),gridspec_kw={'width_ratios':[1,1.5]})
ax=axes[0]
for opt,off,col in [('Adam',-.12,'#477cad'),('SGD',.12,'#087f6b')]:
 for i,k in enumerate(['small','large']):
  s=next(x for x in data if x['optimizer']==opt and x['level']=='group' and x['case']==k);mu,lo,hi=[float(s[x]) for x in ['mean','lower','upper']]
  ax.errorbar(mu,i+off,xerr=[[mu-lo],[hi-mu]],fmt='o',capsize=4,label=opt if i==0 else None,color=col)
ax.axvline(0,color='.5',lw=1);ax.axvline(-.02,color='#a44532',ls='--',label='Polar worse by 0.02');ax.axvline(.02,color='.6',ls=':',label='0.02 improvement');ax.set_yticks([0,1],['Small M (12 geometries)','Large M (4 geometries)']);ax.set(xlabel='pinv_64 - polar_64 CE\npositive favors polar',title='M4: prespecified norm groups',ylim=(-.6,1.7));ax.legend(fontsize=9,loc='upper right');ax.grid(axis='x',alpha=.2)
ax=axes[1];names=[x['case'] for x in data if x['optimizer']=='SGD' and x['level']=='geometry']
for opt,off,col in [('Adam',-.13,'#477cad'),('SGD',.13,'#087f6b')]:
 for i,name in enumerate(names):
  s=next(x for x in data if x['optimizer']==opt and x['level']=='geometry' and x['case']==name);mu,lo,hi=[float(s[x]) for x in ['mean','lower','upper']]
  ax.errorbar(mu,i+off,xerr=[[mu-lo],[hi-mu]],fmt='o',capsize=2,markersize=3,color=col)
ax.axvline(0,color='.5',lw=1);ax.axvline(-.02,color='#a44532',ls='--');ax.set_yticks(range(len(names)),[x.replace('0.6098349456332522','0.609835') for x in names],fontsize=9);ax.invert_yaxis();ax.set(xlabel='pinv_64 - polar_64 CE (95% paired CI)',title='All geometries retained');ax.grid(axis='x',alpha=.2)
fig.suptitle('Polar has a larger advantage under SGD; Adam gains remain small',fontsize=14,y=.99)
fig.text(.01,.01,'Groups fixed by exact truncated pinv ||M||2 > 2; relative SVD cutoff = 0.1. All SGD methods selected LR = 0.3.\n8 evaluation seeds per optimizer; 3 disjoint SGD tuning seeds. Intervals are pointwise, not simultaneous.',fontsize=9)
fig.tight_layout(rect=[0,.06,1,.96]);finish(fig,'E6')
print('Rendered E4/E6 PNG and PDF.')
