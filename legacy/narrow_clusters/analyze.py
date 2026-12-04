import os,pathlib,sys,json,hashlib,csv,platform
R=pathlib.Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(R/'figures/mpl_cache');sys.path.insert(0,str(R/'shared/src'))
import experiment as E
import numpy as np
from scipy.special import jn_zeros,j0

def read(v,f='all_runs.json'):return json.loads((R/v/'results'/f).read_text())
def agg(rows,a,b,filterfn=lambda x:True):
 rr=[x for x in rows if filterfn(x)];vals=[]
 for s in E.SEEDS:
  cs=sorted(set(x['case'] for x in rr if x['seed']==s));vals.append(np.mean([next(x['service']['ce'] for x in rr if x['seed']==s and x['case']==c and x['method']==a)-next(x['service']['ce'] for x in rr if x['seed']==s and x['case']==c and x['method']==b) for c in cs]))
 return E.bootstrap(vals)
def av(rows,m,metric='accuracy',fn=lambda x:True):return float(np.mean([x['service'][metric] for x in rows if x['method']==m and fn(x)]))
def support(st):return st['mean']>=.02 and st['ci95'][0]>0 and st['positive_seeds']>=6
out={}
v0=read('V0','results.json');original=json.loads((R.parents[1]/'input/branches/statistical_adjoint/geometry_v1/results/all_runs.json').read_text());assert len(original)==256
v0audit=[]
for c in v0['cases']:
 rr=[x for x in original if x['case']==c['case']];assert sorted(x['seed'] for x in rr)==list(range(381000,381016))
 vals=[x['arms']['raw']['population_conditional_cosine'] for x in rr];mean=float(np.mean(vals));assert abs(mean-c['reported_raw_cosine'])<5.1e-6
 v0audit.append({'case':c['case'],'original_seeds':len(rr),'exact_mean_cosine':mean,'prediction_error':abs(c['predicted_cosine']-mean),'per_seed':vals})
(R/'V0/results/record_audit.json').write_text(json.dumps(v0audit,indent=2));out['H1']={'table_max_error':v0['max_error'],'exact_record_max_error':max(x['prediction_error'] for x in v0audit),'above_005':v0['over_005'],'wrong_signs':v0['wrong_signs']}
r=read('V1');sel=lambda x:x['geometry']['magnitude']>.9 and abs(x['geometry']['phase_degrees'])>90
st=agg(r,'raw','phase',sel);out['H2']={'primary':st,'high_coherence_cases':sorted(set(x['case'] for x in r if sel(x))),'raw_acc':av(r,'raw',fn=sel),'phase_acc':av(r,'phase',fn=sel),'csi_acc':av(r,'csi',fn=sel),'supported':support(st) and av(r,'raw',fn=sel)<.8 and av(r,'phase',fn=sel)>=.9}
r=read('V2');out['V2']={'doppler_minus_phase':agg(r,'doppler','phase'),'all_cases_equivalent_002':all(x['contrasts']['doppler-minus-phase']['ci95'][0]>-.02 and x['contrasts']['doppler-minus-phase']['ci95'][1]<.02 for x in read('V2','summary.json').values())}
out['H3']={}
for task,file in [('geometry','all_runs.json'),('message','message_runs.json')]:
 r=read('V3',file);out['H3'][task]={m:agg(r,m,'scalar') for m in ['phase','phase2','phase1']}
 for m in out['H3'][task]:
  x=out['H3'][task][m];x['noninferior']=x['ci95'][1]<.02;x['inferior']=x['ci95'][0]>.02
r=read('V4');out['H4']={}
for kind in sorted(set(x['kind'] for x in r)):
 rr=[x for x in r if x['kind']==kind];err=[abs(x['actual_boundary_lambda']-x['predicted_boundary_lambda']) for x in rr if x['actual_boundary_lambda'] is not None and x['predicted_boundary_lambda'] is not None]
 out['H4'][kind]={'c_phase_degrees':[x['c_phase_degrees'] for x in rr],'scalar_boundary_degrees':[x['scalar_phase_boundary_degrees'] for x in rr],'actual_boundaries':[x['actual_boundary_lambda'] for x in rr],'predicted_boundaries':[x['predicted_boundary_lambda'] for x in rr],'mean_true_gradient_squared':float(np.mean([x['c']['real'] for x in rr])),'boundary_errors':err,'errors_over_002':sum(e>.02 for e in err),'fd_max':max(x['fd_error'] for x in rr),'identity_residual_max':max(x['scalar_identity_error'] for x in rr)}
r=read('V5');negative=[.45,.55,.7];positive=[1.05,1.2,1.35]
vals=[]
for s in E.SEEDS:
 def ce(ds):return np.mean([x['service']['ce'] for x in r if x['seed']==s and x['method']=='raw' and x['geometry']['displacement_lambda'] in ds])
 vals.append(ce(negative)-ce(positive))
st=E.bootstrap(vals);sel=lambda x:x['geometry']['displacement_lambda'] in positive
out['H5']={'negative_minus_positive_raw_ce':st,'supported_revival':support(st),'zeros_lambda':(jn_zeros(0,3)/(2*np.pi)).tolist(),'positive_raw_acc':av(r,'raw',fn=sel),'positive_raw_ce':av(r,'raw','ce',sel),'positive_csi_ce':av(r,'csi','ce',sel),'negative_raw_acc':av(r,'raw',fn=lambda x:x['geometry']['displacement_lambda'] in negative),'no_overlap_grid':all(abs(x['geometry']['displacement_lambda']*2-round(x['geometry']['displacement_lambda']*2))>1e-10 for x in r),'j0_max_error':max(abs(complex(x['geometry']['rho']['real'],x['geometry']['rho']['imag'])-j0(2*np.pi*x['geometry']['displacement_lambda'])) for x in r)}
(R/'PRIMARY_RESULTS.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
# Full run integrity and resource ledgers.
ledgers=[]
for v in ['V1','V2','V3','V5']:
 rr=read(v);keys=[(x['seed'],x['case'],x['method']) for x in rr];assert len(keys)==len(set(keys))
 for x in rr:
  co=x['costs'];assert co['rf_observations']<=8000 and np.isfinite(x['service']['ce']);assert x['service']['max_tx_energy']<=1+1e-10
  assert x['gain_quant_clips']==0
  ledgers.append({'experiment':v,'task':'geometry','seed':x['seed'],'case':x['case'],'method':x['method'],'RF':co['rf_observations'],'pilot_RF':co['temporal_calibration_pilot_observations']+co['current_csi_pilot_observations'],'control_bits':co['control_bits'],'samples':co['training_labels'],'pilot_pairs':co['temporal_pairs']})
for x in read('V3','message_runs.json'):
 co=x['ledger'];assert co['rf_vectors']<=32768;assert x['checks']['gradient_clips']==0  # norm-floor clips are retained observed outcomes, not invalid runs
 ledgers.append({'experiment':'V3','task':'message','seed':x['seed'],'case':x['case'],'method':x['method'],'RF':co['rf_vectors'],'pilot_RF':10880 if x['method']=='csi' else 320,'control_bits':co['control_bits'],'samples':co['training_blocks'],'pilot_pairs':0 if x['method']=='csi' else 64})
with (R/'BUDGET_LEDGER.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(ledgers[0]));w.writeheader();w.writerows(ledgers)
# Frozen files and source input checked without rewriting their manifests.
checks=[]
for v in ['V1','V2','V3','V4','V5','V6']:
 for mf in (R/v).glob('freeze*.json'):
  frozen=json.loads(mf.read_text());base=R/v if v=='V6' else R
  for name,sha in frozen['hashes'].items():checks.append({'manifest':str(mf.relative_to(R)),'file':name,'unchanged':hashlib.sha256((base/name).read_bytes()).hexdigest()==sha})
assert all(x['unchanged'] for x in checks)
before=json.loads((R/'input_hashes_before.json').read_text());diff=[]
for p,h in before.items():
 if hashlib.sha256((R.parents[1]/p).read_bytes()).hexdigest()!=h:diff.append(p)
assert not diff
(R/'INTEGRITY.json').write_text(json.dumps({'input_files':len(before),'input_changed':diff,'frozen_checks':checks,'message_norm_clips':{m:sum(x['checks']['norm_clips'] for x in read('V3','message_runs.json') if x['method']==m) for m in ['phase','phase2','phase1','scalar','doppler','csi']},'training_rows':len(ledgers),'checks':'unique rows, finite CE, RF budgets, peak power, frozen hashes, input hashes'},indent=2))
# Simple shareable evidence figure from frozen results, no new fitting.
try:
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 (R/'figures').mkdir(exist_ok=True);fig,ax=plt.subplots(1,3,figsize=(14,4))
 ss=read('V1','summary.json');dd=[.1,.2,.3,.4,.5]
 for m in ['raw','phase','doppler','csi']:ax[0].plot(dd,[ss[f'k50/{d}']['arms'][m]['accuracy'] for d in dd],'-o',label=m)
 ax[0].set(title='V1: kappa=50, high coherence',xlabel='Displacement / wavelength',ylabel='Test accuracy');ax[0].legend()
 ss=read('V2','summary.json')
 for m in ['phase','doppler','csi']:ax[1].plot(dd,[ss[f'broad/{d}']['arms'][m]['ce'] for d in dd],'-o',label=m)
 ax[1].set(title='V2: broad asymmetric spectrum',xlabel='Displacement / wavelength',ylabel='Test cross entropy');ax[1].legend()
 ss=read('V5','summary.json');dd=[v['geometry']['displacement_lambda'] for v in ss.values()]
 for m in ['raw','phase','csi']:ax[2].plot(dd,[v['arms'][m]['accuracy'] for v in ss.values()],'-o',label=m)
 for z in out['H5']['zeros_lambda']:ax[2].axvline(z,color='grey',ls=':',alpha=.5)
 ax[2].set(title='V5: isotropic revival',xlabel='Displacement / wavelength',ylabel='Test accuracy');ax[2].legend()
 fig.tight_layout();fig.savefig(R/'figures/evidence.png',dpi=160);fig.savefig(R/'figures/evidence.pdf');plt.close(fig)
except Exception as e:(R/'figures_error.txt').write_text(repr(e))
