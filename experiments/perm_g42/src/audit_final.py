"""Independent artifact audit; do not train or choose endpoints."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
import json,hashlib,math
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
R=Path(__file__).resolve().parents[1];C=json.loads((R/'configs/config.json').read_text())
np.seterr(invalid='raise',over='raise',divide='raise')
def load(p):return json.loads(p.read_text())
def stat(x):
 x=np.asarray(x);ix=np.random.default_rng(C['bootstrap_seed']).integers(0,8,(20000,8));return np.mean(x),np.quantile(np.mean(x[ix],axis=1),[.025,.975])
def corr(x,y):
 a=rankdata(x);b=rankdata(y);a-=a.mean();b-=b.mean();return np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b))
def test(data,W,w,b):
 ce=[];ac=[]
 for a,ww,bb in zip(W,w,b):
  x=np.sum(a[None,:,:]*data['ti'][:,None,:],axis=2)
  y=np.sum(data['tf']*x[:,None,:],axis=2)+data['tn']
  z=bb+np.sum(ww[None,:]*np.tanh(abs(y)**2),axis=1)
  ce.append(np.mean(np.logaddexp(0,z)-data['tl']*z));ac.append(np.mean((z>=0)==data['tl']))
 return np.array(ce),np.array(ac)
out={};frozen=[]
for name in ['freeze_precheck.json','freeze_formal.json','freeze_orchestration.json','freeze_acceleration.json']:
 for p,h in load(R/name)['hashes'].items():assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p
 frozen.append(name)
out['freeze_manifests_pass']=frozen
old=load(R/'READONLY_HASHES_BEFORE.json');new={p:hashlib.sha256((R.parents[1]/p).read_bytes()).hexdigest() for p in old};assert old==new
(R/'READONLY_HASHES_AFTER.json').write_text(json.dumps(new,indent=2));out['readonly_sources_unchanged']=True
raw=[json.loads(s) for s in (R/'results/formal_raw.jsonl').read_text().splitlines()];primary=load(R/'results/primary.json');cells=[];maxerr=0.;models=0
for p in primary:
 n=p['n'];angle=p['angle'];dest=R/f'results/n{n}_a{angle}';rr=[r for r in raw if r['n']==n and r['angle']==angle]
 by={m:sorted([r for r in rr if r['method']==m],key=lambda z:z['seed']) for m in p['summary']}
 for m,rows in by.items():
  assert [r['seed'] for r in rows]==C['seeds']
  for key in ['ce','accuracy']:
   mean,ci=stat([r[key] for r in rows]);assert abs(mean-p['summary'][m][key]['mean'])<1e-13 and np.max(abs(ci-p['summary'][m][key]['ci95']))<1e-13
 for target,lhs,rhs in [('CE_gain','S0','S_LAP'),('CE_gap','S_LAP','polar_64')]:
  mean,ci=stat([x['ce']-y['ce'] for x,y in zip(by[lhs],by[rhs])]);assert abs(mean-p[target]['mean'])<1e-13 and np.max(abs(ci-p[target]['ci95']))<1e-13
 for seed in C['seeds']:
  with np.load(dest/f'world_{seed}.npz') as d:
   for fn in [f'main_models_{seed}.npz',f'csi_model_{seed}.npz']:
    with np.load(dest/fn) as model:
     ce,ac=test(d,model['W'],model['w'],model['b']);err=max(np.max(abs(ce-model['ce'])),np.max(abs(ac-model['accuracy'])));assert err<1e-11;maxerr=max(maxerr,float(err));models+=len(ce)
 cells.append(dict(n=n,angle=angle,rows=len(rr)))
out['main_cells']=cells;out['main_models_independently_retested']=models;out['independent_test_max_error']=maxerr
exhaust=[];cofile=R/'results/correlations.json'
if cofile.exists():
 for co in load(cofile):
  n=co['n'];ang=co['angle'];dest=R/f'results/n{n}_a{ang}';ex=dest/'exhaustive';asn=np.load(dest/'assignments.npz');perms=asn['perms'];scores=asn['scores'];sel=load(dest/'selection.json');g=np.load(dest/'geometry.npz')
  assert len(perms)==math.factorial(n) and np.unique(perms,axis=0).shape[0]==len(perms)
  assert np.all(np.sort(perms,axis=1)==np.arange(n))
  score_check=np.sum(g['cross'].real[perms,np.arange(n)],axis=1);assert np.max(abs(score_check-scores))<1e-13
  arr=[];cearr=[];errs=[];chunkerr=0;power=0
  for seed in C['seeds']:
   with np.load(ex/f'seed_{seed}.npz') as archive:model={k:archive[k] for k in ['W','w','b','accuracy','ce']}
   assert model['accuracy'].shape==(len(perms),)
   assert np.isfinite(model['ce']).all() and np.max(np.sqrt(np.sum(abs(model['W'])**2,axis=(1,2))))<=1/np.sqrt(3)+1e-12
   arr.append(model['accuracy']);cearr.append(model['ce']);seen=np.zeros(len(perms),int)
   for f in sorted(ex.glob(f's{seed}_chunk*.npz')):
    ch=np.load(f);s=int(ch['start']);e=int(ch['end']);seen[s:e]+=1
    for k in ['W','w','b','accuracy','ce']:chunkerr=max(chunkerr,float(np.max(abs(ch[k]-model[k][s:e]))))
    power=max(power,float(ch['max_forward_power']),float(ch['max_reverse_power']))
   assert np.all(seen==1) and chunkerr==0 and power<=1+1e-10
   selected=sorted(set([sel['S0'],sel['LAP'],sel['heuristic'],len(perms)//2,len(perms)-1]))
   with np.load(dest/f'world_{seed}.npz') as data:
    ce,ac=test(data,model['W'][selected],model['w'][selected],model['b'][selected]);err=max(np.max(abs(ce-model['ce'][selected])),np.max(abs(ac-model['accuracy'][selected])));assert err<1e-11;errs.append(float(err))
   mainfile=dest/f'main_models_{seed}.npz'
   if mainfile.exists():
    main=np.load(mainfile);idx=[sel['S0'],sel['LAP'],sel['heuristic']]
    for key in ['W','w','b','ce','accuracy']:assert np.max(abs(main[key][:3]-model[key][idx]))<1e-9
  arr=np.array(arr);cearr=np.array(cearr);agg=np.load(ex/'aggregate.npz');mean=arr.mean(0)
  assert np.max(abs(mean-agg['mean_accuracy']))<1e-13 and np.max(abs(cearr.mean(0)-agg['mean_ce']))<1e-13
  rho=float(corr(np.round(scores,12),mean));assert abs(rho-co['spearman'])<1e-12
  exhaust.append(dict(n=n,angle=ang,candidates=len(perms),complete_seeds=len(arr),total_models=len(arr)*len(perms),spearman_independent=rho,all_chunks_exactly_once=True,chunk_seed_exact_match=True,all_models_finite_and_power_bounded=True,independent_test_models_per_seed=len(selected),independent_test_max_error=max(errs),main_and_exhaustive_parameters_match=True))
out['exhaustive']=exhaust
completion=load(R/'results/completion.json');events=load(R/'results/stop_events.json')
for ev in events:
 line=ev['line'];n=int(ev['cell'].split('_')[0][1:]);ang=int(ev['cell'].split('_')[1][1:]);order=[(a,b) for a in [7,9] for b in [15,37,73]]
 if line=='G42.3':assert all(order.index((x['n'],x['angle']))<=order.index((n,ang)) for x in load(cofile))
out['stop_events_verified']=len(events);out['all_passed']=True
(R/'results/verification_final.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
