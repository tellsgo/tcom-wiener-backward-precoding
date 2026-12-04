"""Standalone postprocessing from retained raw rows; never runs training."""
import os
from pathlib import Path
R=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(R/'figures/mpl_cache')
import json,csv,hashlib,datetime
import numpy as np

def load(p):return json.loads((R/p).read_text())
def save(p,x):(R/p).write_text(json.dumps(x,indent=2,ensure_ascii=False))
def table(p,rows):
 with (R/p).open('w') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def stat(v):
 v=np.asarray(v);ix=np.random.default_rng(9999999).integers(0,8,(20000,8));lo,hi=np.percentile(v[ix].mean(1),[2.5,97.5])
 return {'mean':float(v.mean()),'lower':float(lo),'upper':float(hi)}
rows={v:load(v+'/results/all_runs.json') for v in ['E4','E6','E5']}
ps={v:load(v+'/results/primary.json') for v in rows};tune=load('E6/results/tuning_all_runs.json')
summ=[];costs=[]
for v,rr in rows.items():
 detail=[]
 for r in rr:
  ci=r['calibration'];g=r['geometry'];d={'experiment':v,'seed':r['seed'],'spectrum':g['spectrum'],'d':g['displacement_lambda'],'method':r['method'],'optimizer':r['optimizer'],'ce':r['service']['ce'],'accuracy':r['service']['accuracy'],'norm_group':g['norm_group'],'exact_pinv_M_norm':g['exact_pinv_M_norm'],'estimated_M_norm':ci.get('M_spectral_norm',''),'estimated_A_rank':ci.get('rank',''),'estimated_A_relative_error':r['calibration_relative_error'],'matrix_clips':ci.get('matrix_clips',0),'channel_clips':ci.get('channel_clips',0),'gain_clips':r['gain_quant_clips'],'matrix_quant_decode_error':ci.get('quant_decode_error_fro','')}
  detail.append(d)
 table(v+'/results/RAW_METRICS.csv',detail)
 by={}
 for r in rr:by.setdefault((r['geometry']['spectrum'],r['geometry']['displacement_lambda'],r['method']),[]).append(r)
 one=[]
 for (sp,d,m),gr in by.items():
  gr=sorted(gr,key=lambda x:x['seed']);s=stat([r['service']['ce'] for r in gr]);one.append({'experiment':v,'spectrum':sp,'d':d,'method':m,'n_seeds':8,'ce_mean':s['mean'],'ce_lower':s['lower'],'ce_upper':s['upper'],'accuracy_mean':float(np.mean([r['service']['accuracy'] for r in gr]))})
 table(v+'/results/SUMMARY.csv',one);summ.extend(one)
for v,stage,rr in [(v,'evaluation',rr) for v,rr in rows.items()]+[('E6','tuning',tune)]:
 for i,r in enumerate(rr):
  c=r['costs'];costs.append({'experiment':v,'stage':stage,'row_index':i,'seed':r['seed'],'spectrum':r['geometry']['spectrum'],'d_lambda':r['geometry']['displacement_lambda'],'method':r['method'],'optimizer':r['optimizer'],'learning_rate':r['learning_rate'],'pilot_pairs':c['temporal_pairs'],'calibration_rf':c['temporal_calibration_pilot_observations'],'forward_rf':c['forward_data_observations'],'reverse_rf':c['reverse_seed_observations'],'csi_pilot_rf':c['current_csi_pilot_observations'],'total_rf':c['rf_observations'],'pilot_sharing_bits':c['calibration_channel_sharing_bits'],'matrix_sharing_bits':c['correction_matrix_sharing_bits'],'norm_bits':c['seed_norm_bits'],'digital_gradient_bits':c['digital_gradient_bits'],'control_bits':c['control_bits'],'oracle_statistics':c['oracle_statistics'],'oracle_free_matrix':c['oracle_free_matrix'],'nominal_matrix_payload_bits':c['matrix_payload_equivalent_bits'],'training_examples':c['training_labels'],'test_examples':8192,'wait_seconds_per_return':c['return_wait_seconds_example'],'physical_age_only':True})
table('BUDGET_LEDGER.csv',costs);table('figures/E4_data.csv',[x for x in summ if x['experiment']=='E4'])
table('E4/results/DELAYS.csv',[{'natural_d':d,'delayed_d':.6098349456332522,'natural_wait_ms':d*299792458/3.5e9/15*1000,'delayed_wait_ms':.6098349456332522*299792458/3.5e9/15*1000,'extra_wait_ms':(.6098349456332522-d)*299792458/3.5e9/15*1000} for d in [.38,.4,.42]])
comp=[]
for opt,p in [('SGD',ps['E6']),('Adam',ps['E5']['M4_Adam'])]:
 for kind,key in [('group','groups'),('geometry','per_geometry')]:
  for name,s in p[key].items():
   comp.append({'optimizer':opt,'level':kind,'case':name,'contrast':'pinv_64 - polar_64','mean':s['mean'],'lower':s['ci95'][0],'upper':s['ci95'][1],**{f'seed_{i}':x for i,x in enumerate(s['per_seed'])}})
table('figures/E6_data.csv',comp);table('E6/results/PAIRED_COMPARISONS.csv',[r for r in comp if r['optimizer']=='SGD']);table('E5/results/M4_ADAM_COMPARISONS.csv',[r for r in comp if r['optimizer']=='Adam'])
far=[]
for level,key in [('geometry','per_geometry'),('spectrum','by_spectrum')]:
 for name,cc in ps['E5'][key].items():
  for contrast,s in cc.items():far.append({'level':level,'case':name,'contrast':contrast,'mean':s['mean'],'lower':s['ci95'][0],'upper':s['ci95'][1],**{f'seed_{i}':x for i,x in enumerate(s['per_seed'])}})
for contrast,s in ps['E5']['all_far'].items():far.append({'level':'all','case':'all10','contrast':contrast,'mean':s['mean'],'lower':s['ci95'][0],'upper':s['ci95'][1],**{f'seed_{i}':x for i,x in enumerate(s['per_seed'])}})
table('E5/results/PAIRED_COMPARISONS.csv',far)
sel=load('E6/results/selected_learning_rates.json');table('E6/results/LR_GRID.csv',[{'method':m,'learning_rate':float(lr),'mean_tuning_ce':v,'selected':float(lr)==sel['selected'][m]} for m,vals in sel['scores'].items() for lr,v in vals.items()])
# Independently reconstruct all main contrasts without importing training/statistic modules.
lookup={v:{(r['seed'],r['geometry']['spectrum'],r['geometry']['displacement_lambda'],r['method']):r['service']['ce'] for r in rr} for v,rr in rows.items()}
checks=[]
def compare(values,s,label):
 a=stat(values);assert np.allclose(values,s['per_seed'],rtol=0,atol=1e-12),label
 assert np.allclose([a['mean'],a['lower'],a['upper']],[s['mean'],*s['ci95']],rtol=0,atol=1e-12),label
 checks.append(label)
idx=lookup['E4'];seeds=range(9400000,9400008);near=[.38,.4,.42];ref=[.55,.7];d1=.6098349456332522
for m,s in ps['E4']['gaps'].items():compare([np.mean([idx[z,'isotropic',d,m] for d in near])-np.mean([idx[z,'isotropic',d,m] for d in ref]) for z in seeds],s,'E4gap'+m)
for k,p in ps['E4']['spatial'].items():
 compare([np.mean([idx[z,'isotropic',d,'phase_64']-idx[z,'isotropic',d,k+'_64'] for d in near]) for z in seeds],p['M2_improvement'],'E4M2'+k)
 compare([np.mean([idx[z,'isotropic',d,k+'_64'] for d in near])-idx[z,'isotropic',d1,'phase_64'] for z in seeds],p['M3_difference'],'E4M3'+k)
for label,p,ix,ss in [('SGD',ps['E6'],lookup['E6'],range(9600000,9600008)),('Adam',ps['E5']['M4_Adam'],dict(lookup['E4'],**{})|lookup['E5'],seeds)]:
 for group,cc in p['group_cases'].items():compare([np.mean([ix[z,sp,d,'pinv_64']-ix[z,sp,d,'polar_64'] for sp,d in cc]) for z in ss],p['groups'][group],label+'M4'+group)
 for name,s in p['per_geometry'].items():
  sp,ds=name.split('/');d=float(ds);compare([ix[z,sp,d,'pinv_64']-ix[z,sp,d,'polar_64'] for z in ss],s,label+name)
for scope,results in [('geometry',ps['E5']['per_geometry']),('spectrum',ps['E5']['by_spectrum']),('all',{'all':ps['E5']['all_far']})]:
 for name,cc in results.items():
  cells=[(sp,d) for sp in ['broad','k50'] for d in [.1,.2,.3,.4,.5] if scope=='all' or (scope=='spectrum' and sp==name) or (scope=='geometry' and name==f'{sp}/{d}')]
  for ab,s in cc.items():
   a,b=ab.split('-minus-');compare([np.mean([lookup['E5'][z,sp,d,a]-lookup['E5'][z,sp,d,b] for sp,d in cells]) for z in seeds],s,'M5'+name+ab)
# Independent grid completeness and selection verification.
assert len(tune)==1008
keys={(r['seed'],r['case'],r['method'],r['learning_rate']) for r in tune};assert len(keys)==1008
for m in ['phase_64','pinv_64','polar_64']:
 vals={lr:np.mean([r['service']['ce'] for r in tune if r['method']==m and r['learning_rate']==lr]) for lr in [.01,.03,.1,.3,1.,3.,10.]}
 assert sel['selected'][m]==min(vals,key=lambda x:vals[x])
for v,n in [('E4',288),('E6',384),('E5',336)]:
 assert len(rows[v])==n and len({(r['seed'],r['case'],r['method']) for r in rows[v]})==n
# Raw finite, power, budget, and quantizer validation including tuning.
allrows=sum(rows.values(),[])+tune
assert len(allrows)==2016
for r in allrows:
 assert np.isfinite(r['service']['ce']) and r['service']['max_tx_energy']<=1+1e-10
 assert r['mean_reverse_energy']<=1+1e-10 and r['gain_quant_clips']==0
 c=r['costs'];assert c['rf_observations']==sum(c[k] for k in ['forward_data_observations','reverse_seed_observations','current_csi_pilot_observations','temporal_calibration_pilot_observations'])
 assert c['control_bits']==sum(c[k] for k in ['calibration_channel_sharing_bits','correction_matrix_sharing_bits','seed_norm_bits','loss_feedback_bits','digital_gradient_bits'])
 if r['method']=='polar_64':assert abs(r['calibration']['M_spectral_norm']-1)<1e-12
# Frozen source and all readonly trees.
W=R.parent.parent;before=load('READONLY_HASHES_BEFORE.json');after={p:hashlib.sha256((W/p).read_bytes()).hexdigest() for p in before};assert before==after
readonly_current={str(p.relative_to(W)) for root in [W/'input',R.parent/'20261014_234100',R.parent/'20261015_012014'] for p in root.rglob('*') if p.is_file() and not p.is_symlink()};assert readonly_current==set(before)
for v in rows:
 man=load(v+'/freeze_manifest.json');created=load(f'infra/task_state/m3-{v}-073456/job.json')['created'];assert man['time_unix']<created
 for p,h in man['hashes'].items():assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h
# CSI depends only on spectrum, so equality across displacement is expected and not extra replication.
for v,rr in rows.items():
 for s in set(r['seed'] for r in rr):
  for sp in ['isotropic','broad','k50']:
   cc=[r['service']['ce'] for r in rr if r['seed']==s and r['geometry']['spectrum']==sp and r['method']=='CSI']
   if cc:assert max(cc)-min(cc)<1e-12
save('INTEGRITY.json',{'status':'PASS','readonly_files_unchanged':len(before),'readonly_path_inventory_unchanged':True,'specs_source_unchanged_and_frozen_before_launch':True,'main_statistics_independently_recomputed':checks,'rows':len(allrows),'evaluation_rows':1008,'tuning_rows':1008,'unique_complete_grids':True,'learning_rate_selection_verified':sel['selected'],'power_and_budget_checks':True,'matrix_clips_total':sum(r['calibration'].get('matrix_clips',0) for r in allrows),'pilot_channel_clips_total':sum(r['calibration'].get('channel_clips',0) for r in allrows),'gain_clips_total':sum(r['gain_quant_clips'] for r in allrows),'CSI_invariance_verified':True,'all_rows_retained':True})
save('PRIMARY_RESULTS.json',{'E4':ps['E4'],'E6':ps['E6'],'E5':ps['E5']})
print('Independent audit PASS:',len(allrows),'rows;',len(checks),'contrasts;',len(before),'readonly files.')
