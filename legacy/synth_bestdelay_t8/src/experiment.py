"""EXP_T8: frozen paired tests; local copied backends only."""
import os, sys
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='1'
sys.dont_write_bytecode=True
import json,time,datetime,hashlib,traceback,signal,platform,itertools
from pathlib import Path
import numpy as np
import scipy
import t2 as T, g53 as G, g42 as H, primitives as P
R=Path(__file__).resolve().parents[1];C=json.loads((R/'configs/config.json').read_text())
DEADLINE=datetime.datetime.fromisoformat(C['wall_deadline']).timestamp()
np.seterr(over='raise',invalid='raise',divide='raise',under='ignore')
dump=T.dump;append=T.append

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def check_time():
 if time.time()>=DEADLINE:raise TimeoutError('Frozen six-hour wall deadline')
def freeze_check():
 for p,h in json.loads((R/'freeze.json').read_text())['hashes'].items():assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p

def phase_wait(g):
 grid=np.linspace(g['info']['d_lambda'],g['info']['d_lambda']+3,3001)
 rho=np.einsum('ij,j->i',np.exp(2j*np.pi*grid[:,None]*g['nu']),g['pr'])
 ix=int(np.argmax(abs(rho[1:])))+1;d=float(grid[ix]);tr=np.trace(G.mm(g['ar']*(g['pr']*np.exp(2j*np.pi*d*g['nu'])),g['ar'].conj().T))
 assert abs(tr/np.trace(g['rs'])-rho[ix])<1e-12
 assert d>grid[0] and abs(abs(rho[ix])-max(abs(rho[1:])))<1e-14
 info=dict(d_lambda=d,rho_abs=float(abs(rho[ix])),rho_real=float(rho[ix].real),rho_imag=float(rho[ix].imag),phase_rad=float(np.angle(tr)),extra_wait_ms=float((d-grid[0])/g['info']['doppler_hz']*1000),grid_index=ix,candidate_count=3000)
 return info,np.exp(1j*np.angle(tr))*np.eye(4),dict(grid=grid,rho=rho)

def b1_geometry(cell):
 g=H.geometry(cell['nr'],cell['angle'],cell['d']);perms,scores,ids=H.assignments(g)
 u,s,vh=np.linalg.svd(g['cross']);polar=T.mm(u,vh);lap=H.matrix(perms[ids['LAP']]);tr=float(np.trace(g['cov']).real)
 score=float(np.trace(T.mm(g['cross'].conj().T,lap)).real/tr)
 assert abs(score-scores[ids['LAP']]/tr)<1e-12
 assert abs(np.trace(T.mm(g['cross'].conj().T,polar)).real-s.sum())<1e-10
 assert np.linalg.norm(T.mm(polar.conj().T,polar)-np.eye(cell['nr']))<1e-10
 return g,dict(P=float(s.sum()/tr),R=float(abs(np.trace(g['cross']))/tr),lap_score=score,lap_over_P=float(score/(s.sum()/tr)),lap_permutation=perms[ids['LAP']].tolist()),dict(lap_stat=lap,procrustes_stat_fixed=polar,CSI=np.eye(cell['nr']))

def stat(vals,ix):
 v=np.array(vals,float);assert len(v)==ix.shape[1] and np.isfinite(v).all();boot=v[ix].mean(1)
 return dict(mean=float(v.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),per_seed=v.tolist()),boot

def summary(cell,rows,infos,seeds,dest):
 arms=sorted(set(r['arm'] for r in rows));valid=[];missing=[]
 for arm in arms:
  if all(sorted(r['tone'] for r in rows if r['seed']==s and r['arm']==arm)==list(range(cell['tones'])) for s in seeds):valid.append(arm)
  else:missing.append(arm)
 ix=np.random.default_rng(C['bootstrap_seed']).integers(0,len(seeds),(20000,len(seeds)))
 boots={'indices':ix};out=dict(cell=cell,seeds=seeds,arms={},channel={},channel_per_seed=infos,paired_differences={},incomplete_arms=missing)
 values={}
 for a in valid:
  out['arms'][a]={};values[a]={}
  for metric in ['ce','accuracy']:
   v=np.array([np.mean([r[metric] for r in rows if r['seed']==s and r['arm']==a]) for s in seeds]);values[a][metric]=v
   out['arms'][a][metric],boots[a+'_'+metric]=stat(v,ix)
 for key in ['P','R','lap_score','lap_over_P']:
  out['channel'][key],boots['channel_'+key]=stat([i[key] for i in infos],ix)
 out['qualifies_T84']=bool(out['channel']['lap_score']['mean']<=.351*out['channel']['P']['mean'])
 out['lap_ratio_of_means']=out['channel']['lap_score']['mean']/out['channel']['P']['mean']
 pairs=[('wait_phase','wait'),('procrustes_stat','wait'),('procrustes_stat','wait_phase'),('procrustes_stat_fixed','lap_stat'),('lap_stat','procrustes_stat_fixed'),('procrustes_stat_fixed','procrustes_stat')]
 for a,b in pairs:
  if a not in values or b not in values:continue
  for metric in ['ce','accuracy']:
   key=a+'_minus_'+b+'_'+metric;out['paired_differences'][key],boots[key]=stat(values[a][metric]-values[b][metric],ix)
 if all(a in values for a in ['wait','wait_phase','procrustes_stat']):
  v=values['procrustes_stat']['ce'];x=values['wait']['ce'];y=values['wait_phase']['ce'];boot=v[ix].mean(1)-np.minimum(x[ix].mean(1),y[ix].mean(1))
  out['procrustes_minus_best_wait']=dict(mean=float(v.mean()-min(x.mean(),y.mean())),ci95=np.quantile(boot,[.025,.975]).tolist(),chosen_wait='wait' if x.mean()<=y.mean() else 'wait_phase',selection='min of arm means, reselected within each paired bootstrap');boots['procrustes_minus_best_wait']=boot
 if cell['kind']=='CDL':
  out['waiting']={}
  for key in ['d_base','d_phase','rho_phase_abs','phase_extra_ms','d_old','old_minus_Re_rho','old_extra_ms']:
   vals=[i['waiting'][key] for i in infos]
   if all(v is not None for v in vals):out['waiting'][key],boots['waiting_'+key]=stat(vals,ix)
   else:out['waiting'][key]=dict(per_seed=vals,mean=None)
 np.savez_compressed(dest/'bootstrap.npz',**boots);dump(dest/'summary.json',out);return out

def run_cell(cell,seeds,stage,arms,b1cache):
 dest=R/'results'/stage/cell['id'];dest.mkdir(parents=True,exist_ok=False);rows=[];infos=[]
 for seed in seeds:
  check_time();started=time.time()
  if cell['kind']=='CDL':
   g=T.geometry(cell,seed);info,mats=T.channel_info(g);pw,pm,grid=phase_wait(g);mats.update(wait_phase=pm,procrustes_stat_fixed=mats['procrustes_stat'])
   wi=g['wait_info'];info['waiting']=dict(d_base=g['info']['d_lambda'],d_phase=pw['d_lambda'],rho_phase_abs=pw['rho_abs'],phase_extra_ms=pw['extra_wait_ms'],d_old=wi.get('d_lambda'),old_minus_Re_rho=-wi['rho_real'] if wi['available'] else None,old_extra_ms=1000*wi['extra_wait_s'] if wi['available'] else None)
   np.savez(dest/f'wait_grid_{seed}.npz',**grid);dump(dest/f'geometry_{seed}.json',dict(channel=info,wait=wi,wait_phase=pw,details=g['info']))
   np.savez(dest/f'geometry_{seed}.npz',**{k:v for k,v in g.items() if isinstance(v,np.ndarray)})
   d=T.world(cell,seed,g)
   if 'wait_phase' in arms:d['bphase']=G.synth(d['train_phases'],g,np.exp(2j*np.pi*pw['d_lambda']*g['nu']))
   np.savez(dest/f'raw_{seed}.npz',**d);np.savez(dest/f'matrices_{seed}.npz',**mats)
   for arm in arms:
    if arm=='wait' and not wi['available']:continue
    for k in range(8):
     check_time();row=T.train(d,k,seed,cell,arm,mats[arm]);rows.append(row);append(dest/'rows.jsonl',row)
  else:
   g,info,mats=b1cache[cell['id']];d=H.world(seed,g);m,cal=H.polar(d);mats=dict(mats,polar_64=m)
   np.savez(dest/f'raw_{seed}.npz',**d);np.savez(dest/f'calibration_{seed}.npz',**cal);np.savez(dest/f'matrices_{seed}.npz',**mats)
   physical=[a for a in arms if a!='CSI'];o=H.train(d,seed,cell['nr'],mats=np.stack([mats[a] for a in physical]))
   outputs=[(a,o,i) for i,a in enumerate(physical)];co=H.train(d,seed,cell['nr'],csi=True);outputs.append(('CSI',co,0))
   for arm,out,i in outputs:
    row=dict(cell=cell['id'],seed=seed,tone=0,arm=arm,ce=float(out['ce'][i]),accuracy=float(out['accuracy'][i]),final_W_real=out['W'][i].real.tolist(),final_W_imag=out['W'][i].imag.tolist(),final_w=out['w'][i].tolist(),final_b=float(out['b'][i]),trace=[dict(step=t['step'],ce=t['mean_train_ce'][i]) for t in out['trace']],max_tx_energy=out['max_forward_power'],max_reverse_energy=out['max_reverse_power'],updates=120,training_samples=3840,normalization='ideal' if arm=='CSI' else 'fixed_L',seed_norm_feedback_bits=0,pilot_pairs=64 if arm=='polar_64' else 0)
    rows.append(row);append(dest/'rows.jsonl',row)
  infos.append(info)
  seed_rows=[r for r in rows if r['seed']==seed]
  print(json.dumps(dict(time=now(),stage=stage,cell=cell['id'],seed=seed,seconds=time.time()-started,metrics={a:{m:float(np.mean([r[m] for r in seed_rows if r['arm']==a])) for m in ['ce','accuracy']} for a in sorted(set(r['arm'] for r in seed_rows))})),flush=True)
  del d
 return summary(cell,rows,infos,seeds,dest)

def numerical_audit(b1cache):
 records=[];seed=C['audit_seed']
 for cell in C['cells']:
  check_time()
  if cell['kind']=='CDL':
   g=T.geometry(cell,seed);info,m=T.channel_info(g);pw,pm,grid=phase_wait(g)
   joint=np.block([[g['rs'],g['rt'].conj().T],[g['rt'],g['rs']]]);rt=T.root(joint);err=float(np.max(abs(T.mm(rt,rt.conj().T)-joint)));assert err<1e-9
   ph=T.rng(seed,cell['namespace'],99).uniform(-np.pi,np.pi,(3,len(g['nu'])))
   fast=G.synth(ph,g,g['doppler']);slow=np.einsum('nr,jr->nj',np.exp(1j*ph)*g['doppler'],g['kernel'],optimize=False).reshape(3,8,4,2);assert np.max(abs(fast-slow))<1e-12
   records.append(dict(cell=cell['id'],factor_error=err,trace_error=info['procrustes_trace_error'],unitarity_error=info['procrustes_unitarity_error'],phase_wait=pw,wait_available=g['wait_info']['available']))
  else:
   g,info,m=b1_geometry(cell);b1cache[cell['id']]=(g,info,m)
   dest=R/'results/geometry'/cell['id'];dest.mkdir(parents=True);np.savez(dest/'geometry.npz',**g);np.savez(dest/'matrices.npz',**m);dump(dest/'channel.json',info)
   records.append(dict(cell=cell['id'],bessel_error=g['bessel_error'],factor_error=g['factor_error'],channel=info))
 # Shared CE complex derivative: independently finite-difference, no performance endpoints.
 rr=T.rng(seed,999,1);f=P.cn(rr,(32,4,2));inp=rr.choice([-1.,1.],(32,3));noise=.1*P.cn(rr,(32,4));W=.1*P.cn(rr,(2,3));w=np.full(4,.8);lab=(inp[:,0]*inp[:,1]>0).astype(float)
 def fun(ww):return P.task(np.einsum('bin,bn->bi',f,T.mm(inp,ww.T))+noise,lab,w,-.4)
 _,delta,*_=fun(W);grad=np.einsum('bin,bi,bj->nj',f.conj(),delta,inp)/32;errors=[]
 for part in [1,1j]:
  u=np.zeros_like(W);u[0,0]=part;h=1e-6;actual=(fun(W+h*u)[0].mean()-fun(W-h*u)[0].mean())/(2*h);expected=grad[0,0].real if part==1 else grad[0,0].imag;errors.append(abs(actual-expected))
 assert max(errors)<1e-7
 dump(R/'results/numerical_audit.json',dict(passed=True,checks=records,finite_difference_errors=errors));print('NUMERICAL_AUDIT_PASSED',flush=True)

def local_decision(s,closed,history,events):
 cid=s['cell']['id'];diff=s['paired_differences'];hits={}
 if s['cell']['kind']=='CDL':
  key='wait_phase_minus_wait_ce'
  if key in diff and diff[key]['mean']>.02:hits['T8.1']=dict(delta=diff[key]['mean'])
  qualified=[x for x in history if 'procrustes_minus_best_wait' in x and x['procrustes_minus_best_wait']['mean']>.02]
  if len(qualified)>=3:hits['T8.2']=dict(count=len(qualified),cells=[x['cell']['id'] for x in qualified])
  key='lap_stat_minus_procrustes_stat_fixed_ce'
  if s['qualifies_T84'] and key in diff and diff[key]['mean']<.05:hits['T8.4']=dict(gap=diff[key]['mean'],ratio=s['lap_ratio_of_means'])
 else:
  key='procrustes_stat_fixed_minus_lap_stat_ce'
  if diff[key]['mean']>.01:hits['T8.3']=dict(gap=diff[key]['mean'])
 for line,reason in hits.items():
  if line not in closed:
   closed[line]=dict(cell=cid,reason=reason,time=now());events.append(dict(line=line,action='falsified_stop',**closed[line]));print('FALSIFIED_STOP',line,cid,json.dumps(reason),flush=True)
 dump(R/'results/stop_events.json',events)

def execute():
 freeze_check();b1cache={};numerical_audit(b1cache);gate={}
 all_cdl=['wait_phase','wait','procrustes_stat','lap_stat','procrustes_stat_fixed','CSI'];all_b1=['lap_stat','procrustes_stat_fixed','polar_64','CSI']
 for cell in C['cells']:
  arms=all_cdl if cell['kind']=='CDL' else all_b1;s=run_cell(cell,C['preflight_seeds'],'preflight',arms,b1cache)
  passed=s['arms']['CSI']['accuracy']['mean']>=.9 and not s['incomplete_arms'];gate[cell['id']]=dict(passed=passed,csi_accuracy=s['arms']['CSI']['accuracy']['mean'],available_arms=list(s['arms']),required_arms=arms,missing_arms=sorted(set(arms)-set(s['arms'])))
  dump(R/'results/preflight_gate.json',gate);print('GATE',cell['id'],passed,flush=True)
 dump(R/'formal_start.json',dict(time=now(),freeze_sha256=hashlib.sha256((R/'freeze.json').read_bytes()).hexdigest()))
 history=[];closed={};events=[];skipped=[]
 for cell in C['cells']:
  check_time();cid=cell['id']
  if not gate[cid]['passed']:skipped.append(dict(cell=cid,reason='preflight_failed'));continue
  if cell['kind']=='CDL':
   arms=['procrustes_stat','CSI']
   if not all(k in closed for k in ['T8.1','T8.2']):arms=['wait_phase','wait']+arms
   if 'T8.4' not in closed:arms+=['lap_stat','procrustes_stat_fixed']
   if len(arms)==2:skipped.append(dict(cell=cid,reason='all_CDL_lines_closed'));continue
  else:
   if 'T8.3' in closed:skipped.append(dict(cell=cid,reason='T8.3_closed'));continue
   arms=all_b1
  s=run_cell(cell,C['seeds'],'formal',arms,b1cache);history.append(s);local_decision(s,closed,history,events)
  dump(R/'results/progress.json',dict(completed=[x['cell']['id'] for x in history],closed=closed,skipped=skipped))
 dump(R/'results/completion.json',dict(time=now(),completed=[x['cell']['id'] for x in history],closed=closed,skipped=skipped,finished=True));print('EXPERIMENT_COMPLETE',flush=True)

if __name__=='__main__':
 started=time.time();code=0
 dump(R/'logs/environment.json',dict(time=now(),pid=os.getpid(),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),threads=1,deadline=C['wall_deadline']))
 def timeout(*_):raise TimeoutError('Frozen six-hour wall deadline')
 signal.signal(signal.SIGALRM,timeout);signal.alarm(max(1,int(DEADLINE-time.time())))
 try:execute()
 except BaseException:
  code=1;(R/f'logs/failure_{time.time_ns()}.txt').write_text(traceback.format_exc());traceback.print_exc()
 finally:dump(R/'logs/experiment_exit.json',dict(pid=os.getpid(),exit_code=code,elapsed_s=time.time()-started,cpu_s=time.process_time(),finished=now()))
 sys.exit(code)
