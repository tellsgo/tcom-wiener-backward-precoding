"""Frozen EXP_T2. No imports from the historical run or forbidden directory."""
import os,sys
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import json,time,hashlib,itertools,traceback,datetime,signal,platform
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
import g53,g41,primitives as P
R=Path(__file__).resolve().parents[1];C=json.loads((R/'configs/config.json').read_text());P.C=C
np.seterr(over='raise',invalid='raise',divide='raise',under='ignore')
DEADLINE=datetime.datetime.fromisoformat(C['wall_deadline']).timestamp()
ARMS_A=['S0','scalar_stat','procrustes_stat','lap_stat','CSI']
ARMS_B=['S0','scalar_stat','procrustes_stat','polar_64','lap_stat','wait','CSI']
def dump(path,x):
 path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False));tmp.replace(path)
def append(path,x):
 with path.open('a') as f:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')
def check_time():
 if time.time()>=DEADLINE:raise TimeoutError('Frozen six-hour overall wall deadline')
def freeze_check():
 for p,h in json.loads((R/'freeze.json').read_text())['hashes'].items():assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p

def rng(seed,ns,stream):return np.random.default_rng(np.random.SeedSequence([seed,ns,stream]))
def mm(a,b):return np.einsum('ij,jk->ik',a,b,optimize=False)
def root(x):
 v,u=np.linalg.eigh((x+x.conj().T)/2);assert v.min()>-1e-9,(v.min(),x.shape)
 return mm(u*np.sqrt(np.maximum(v,0)),u.conj().T)

def geometry(cell,seed):
 kind=cell['kind']
 if kind=='two_cluster':
  theta=np.deg2rad(np.concatenate([np.linspace(c-5,c+5,C['a_angles_per_cluster']) for c in [35,35+cell['angle']]]));w=np.full(len(theta),1/len(theta));a=np.exp(1j*np.pi*np.arange(3)[:,None]*np.cos(theta));dop=np.exp(2j*np.pi*cell['d']*np.cos(theta))
  c00=mm(a*w,a.conj().T);c10=mm(a*w*dop,a.conj().T)
  joint=np.block([[c00,c10.conj().T],[c10,c00]])
  return dict(rs=c00,rt=c10,joint=joint,jointroot=root(joint),fac=root(c00),theta=theta,weights=w,doppler=dop)
 if kind=='CDL':
  g=g53.aged(g53.geometry(seed,cell['profile']),cell['speed']);g['wait_info']=g53.wait_geometry(g)
  return g
 g41.C=dict(C,tdl=C['tdls'][cell['profile']],doppler_hz=100)
 g=g41.tdl_geo();g['rt']=g['timecov'][1,0]*g['rs'];g['wait_info']=dict(available=True,d_lambda=.61,extra_wait_s=float((.61-g['times'][1])/100),total_delay_s=.0061)
 return g

def channel_info(g):
 c00,c10=g['rs'],g['rt'];n=len(c00);tr=float(np.trace(c00).real)
 u,sv,vh=np.linalg.svd(c10);polar=mm(u,vh);scalar=np.exp(1j*np.angle(np.trace(c10)))*np.eye(n)
 row,col=linear_sum_assignment(-c10.real);opt=float(c10.real[row,col].sum())
 perms=list(itertools.permutations(range(n)));scores=np.array([sum(c10.real[p[i],i] for i in range(n)) for p in perms]);p=perms[int(np.flatnonzero(scores>=opt-1e-12)[0])];lap=np.zeros((n,n));lap[p,np.arange(n)]=1
 assert abs(scores.max()-opt)<1e-10
 score=float(np.trace(mm(c10.conj().T,lap)).real/tr);r=abs(np.trace(c10))/tr;pv=sv.sum()/tr;rho=np.trace(c10)/tr
 den=np.linalg.norm(c10);res=float(np.linalg.norm(c10-rho*c00)/den) if den else 0.
 trace_err=float(abs(np.trace(mm(c10.conj().T,polar)).real-sv.sum()));unit_err=float(np.linalg.norm(mm(polar.conj().T,polar)-np.eye(n)))
 assert trace_err<1e-10 and unit_err<1e-10
 assert abs(score-sum(c10.real[p[i],i] for i in range(n))/tr)<1e-12
 info=dict(R=float(r),P=float(pv),G=float(pv-r),lambda_min_C00=float(np.linalg.eigvalsh(c00).min()),separability_residual=res,lap_score=score,lap_over_P=score/pv if pv>1e-14 else None,lap_permutation=list(p),procrustes_trace_error=trace_err,procrustes_unitarity_error=unit_err,rho_real=float(rho.real),rho_imag=float(rho.imag),near_zero_C10=bool(den<1e-12))
 return info,dict(S0=np.eye(n),scalar_stat=scalar,procrustes_stat=polar,lap_stat=lap,wait=-np.eye(n),CSI=np.eye(n))

def world(cell,seed,g):
 ns=cell['namespace'];rr=rng(seed,ns,2);tr=rng(seed,ns,3);cr=rng(seed,ns,4);n=C['train_samples'];nt=C['test_samples'];nr=cell['nr'];tones=cell['tones'];extra={}
 if cell['kind']=='two_cluster':
  both=np.einsum('ij,bjn->bin',g['jointroot'],P.cn(rr,(n,2*nr,2)))
  f=both[:,:nr,None,:].transpose(0,2,1,3);b=both[:,nr:,None,:].transpose(0,2,1,3)
  tf=np.einsum('ij,bjn->bin',g['fac'],P.cn(tr,(nt,nr,2)))[:,None]
 elif cell['kind']=='TDL':
  both=g41.tdl_draw(rr,n,g,True);f=both[:,0];b=both[:,1];extra['bneg']=both[:,2]
  cal=g41.tdl_draw(cr,64,g,True);cf=cal[:,0];cb=cal[:,1];tf=g41.tdl_draw(tr,nt,g,False)
 else:
  ph=rr.uniform(-np.pi,np.pi,(n,len(g['nu'])));tph=tr.uniform(-np.pi,np.pi,(nt,len(g['nu'])));cph=cr.uniform(-np.pi,np.pi,(64,len(g['nu'])))
  f=g53.synth(ph,g);b=g53.synth(ph,g,g['doppler']);tf=g53.synth(tph,g);cf=g53.synth(cph,g);cb=g53.synth(cph,g,g['doppler'])
  extra.update(train_phases=ph,test_phases=tph,pilot_phases=cph)
  if g['wait_info']['available']:extra['bneg']=g53.synth(ph,g,np.exp(2j*np.pi*g['wait_info']['d_lambda']*g['nu']))
 d=dict(f=f,b=b,tf=tf,inp=rr.choice([-1.,1.],(n,tones,3)),nf=.1*P.cn(rr,(n,tones,nr)),nb=.03*P.cn(rr,(n,tones,2)),ti=tr.choice([-1.,1.],(nt,tones,3)),tn=.1*P.cn(tr,(nt,tones,nr)),**extra)
 if cell['kind']!='two_cluster':d.update(cf=cf+.1*P.cn(cr,cf.shape),cb=cb+.1*P.cn(cr,cb.shape))
 return d

def train(d,k,seed,cell,arm,m):
 nr=cell['nr'];W=P.cn(rng(seed,cell['namespace'],5),(2,3));W*=.4/np.linalg.norm(W);w=np.full(nr,.8);b=-.4
 aw=P.Adam(W.shape,complex);ar=P.Adam((nr+1,),float);trace=[];max_tx=0.;max_rev=0.;reverse_energy=0.;n=C['train_samples'];bound=16.;fixed=cell['kind']=='two_cluster' or arm in ['lap_stat','procrustes_stat_fixed'];L=8*np.sqrt(nr);key='bneg' if arm=='wait' else 'bphase' if arm=='wait_phase' else 'b'
 for start in range(0,n,32):
  ix=slice(start,start+32);inp=d['inp'][ix,k];lab=(inp[:,0]*inp[:,1]>0).astype(float);x=np.einsum('bi,ni->bn',inp,W)
  max_tx=max(max_tx,float(np.max(np.sum(abs(x)**2,axis=1))));assert max_tx<=1+1e-10
  f=d['f'][ix,k];y=np.einsum('bmn,bn->bm',f,x)+d['nf'][ix,k];loss,s,gw,gb,_=P.task(y,lab,w,b)
  if arm=='CSI':gx=np.einsum('bmn,bm->bn',f.conj(),s)
  else:
   ss=np.einsum('bm,jm->bj',s,m)
   if fixed:
    tx=ss/L;gx=np.einsum('bmn,bm->bn',d[key][ix,k].conj(),ss)+L*d['nb'][ix,k]
   else:
    norms=np.linalg.norm(ss,axis=1);assert norms.max()<bound+1e-10
    tx=ss/np.maximum(norms,1e-15)[:,None];gain=np.rint(np.clip(norms,0,bound)/bound*65535)/65535*bound
    gx=(np.einsum('bmn,bm->bn',d[key][ix,k].conj(),tx)+d['nb'][ix,k])*gain[:,None]
   energy=np.sum(abs(tx)**2,axis=1);max_rev=max(max_rev,float(energy.max()));assert max_rev<=1+1e-10;reverse_energy+=float(energy.sum())
  grad=np.einsum('bn,bi->ni',gx,inp)/len(inp);W=aw.step(W,grad,.025);W*=min(1,1/np.sqrt(3)/max(np.linalg.norm(W),1e-15))
  pars=np.clip(ar.step(np.r_[w,b],np.r_[gw,gb],.06),-4,4);w=pars[:nr];b=float(pars[nr]);assert np.isfinite(W).all() and np.isfinite(pars).all()
  if start%640==0 or start+32==n:trace.append(dict(step=start//32+1,ce=float(loss.mean()),encoder_norm=float(np.linalg.norm(W))))
 return dict(seed=seed,tone=k,cell=cell['id'],arm=arm,**g53.evaluate(d,k,W,w,b),trace=trace,max_tx_energy=max_tx,max_reverse_energy=max_rev,mean_reverse_energy=reverse_energy/n,final_W_real=W.real.tolist(),final_W_imag=W.imag.tolist(),final_w=w.tolist(),final_b=b,training_samples=n,updates=120,pilot_pairs=64 if arm=='polar_64' else 0,seed_norm_feedback_bits=0 if fixed or arm=='CSI' else 16*n,normalization='ideal' if arm=='CSI' else 'fixed_L' if fixed else 'unit_16bit_norm')

def stat(x):
 x=np.asarray(x,float);assert np.isfinite(x).all();ix=np.random.default_rng(C['bootstrap_seed']).integers(0,len(x),(20000,len(x)))
 return dict(mean=float(x.mean()),ci95=np.quantile(x[ix].mean(1),[.025,.975]).tolist(),per_seed=x.tolist())
def summarize(cell,rows,infos,seeds):
 arms=sorted(set(r['arm'] for r in rows));v={a:{m:np.array([np.mean([r[m] for r in rows if r['seed']==s and r['arm']==a]) for s in seeds]) for m in ['ce','accuracy']} for a in arms}
 out=dict(cell=cell,completed_seeds=seeds,arms={a:{m:stat(x) for m,x in metrics.items()} for a,metrics in v.items()},channel={k:stat([info[k] for info in infos]) for k in ['R','P','G','lambda_min_C00','separability_residual','lap_score']},channel_per_seed=infos)
 out['gain']=stat(v['scalar_stat']['ce']-v['procrustes_stat']['ce'])
 out['paired_differences']={a+'_minus_scalar':stat(v[a]['ce']-v['scalar_stat']['ce']) for a in ['procrustes_stat','polar_64','lap_stat'] if a in v}
 out['paired_differences']['lap_minus_procrustes']=stat(v['lap_stat']['ce']-v['procrustes_stat']['ce'])
 if 'wait' in v:out['paired_differences']['wait_minus_CSI']=stat(v['wait']['ce']-v['CSI']['ce'])
 out['lap_over_P']=out['channel']['lap_score']['mean']/out['channel']['P']['mean'] if out['channel']['P']['mean']>1e-14 else None
 return out

def run_cell(cell,seeds,stage):
 dest=R/'results'/stage/cell['id'];dest.mkdir(parents=True,exist_ok=False);rows=[];infos=[];arms=ARMS_A if cell['kind']=='two_cluster' else ARMS_B;missing=[]
 for seed in seeds:
  check_time();t=time.time();g=geometry(cell,seed);info,mats=channel_info(g);infos.append(info);d=world(cell,seed,g)
  np.savez(dest/f'raw_{seed}.npz',**d)
  np.savez(dest/f'geometry_{seed}.npz',**{k:v for k,v in g.items() if isinstance(v,np.ndarray)})
  dump(dest/f'geometry_{seed}.json',dict(channel=info,wait=g.get('wait_info'),details=g.get('info')))
  if 'polar_64' in arms:
   mats['polar_64'],cal,ci=g53.calibrate(d,g);np.savez(dest/f'calibration_{seed}.npz',**cal);dump(dest/f'calibration_{seed}.json',ci)
  np.savez(dest/f'matrices_{seed}.npz',**mats)
  sr=[]
  for arm in arms:
   if arm=='wait' and not g['wait_info']['available']:
    missing.append(dict(seed=seed,arm=arm,reason='no reachable negative minimum in frozen interval'));continue
   for k in range(cell['tones']):sr.append(train(d,k,seed,cell,arm,mats[arm]))
  for row in sr:append(dest/'rows.jsonl',row)
  rows+=sr
  print(json.dumps(dict(stage=stage,cell=cell['id'],seed=seed,elapsed_s=time.time()-t,summary={a:{m:float(np.mean([r[m] for r in sr if r['arm']==a])) for m in ['ce','accuracy']} for a in sorted(set(r['arm'] for r in sr))})),flush=True)
  del d,g
 # Wait availability must hold for all seeds; otherwise retain raw rows but exclude partial arm from inference.
 valid_rows=[r for r in rows if not (r['arm']=='wait' and missing)]
 out=summarize(cell,valid_rows,infos,seeds);out['missing']=missing;dump(dest/'summary.json',out);return out

def local_falsification(s):
 c=s['cell'];ch={k:v['mean'] for k,v in s['channel'].items()};gain=s['gain']['mean'];diff=s['paired_differences'];out={}
 if c['kind']=='TDL':
  best=max(-diff[a+'_minus_scalar']['mean'] for a in ['procrustes_stat','polar_64','lap_stat']);wg=diff.get('wait_minus_CSI',{}).get('mean')
  if best>.05 or (wg is not None and wg>.08):out['T2.1']=dict(best_spatial_gain=best,wait_minus_CSI=wg)
 if ch['R']>=.6 and gain>.06:out['T2.2']=dict(R=ch['R'],gain=gain)
 if ch['R']<=.35 and ch['P']>=.8 and gain<.05:out['T2.3']=dict(R=ch['R'],P=ch['P'],gain=gain)
 if c['kind']=='CDL' and ch['lap_score']>=.9*ch['P'] and diff['lap_minus_procrustes']['mean']>.10:out['T2.6']=dict(score=ch['lap_score'],P=ch['P'],gap=diff['lap_minus_procrustes']['mean'])
 if c['kind']=='two_cluster' and c['d']==.383 and gain>.06:out['T2.7']=dict(gain=gain)
 return out

def numerical_audit():
 seed=C['audit_seed'];records=[]
 for cell in C['cells']:
  g=geometry(cell,seed);info,m=channel_info(g);joint=np.block([[g['rs'],g['rt'].conj().T],[g['rt'],g['rs']]])
  err=float(np.linalg.norm(mm(root(joint),root(joint).conj().T)-joint));assert err<1e-9
  if cell['kind']=='two_cluster' and cell['d']==.383:assert info['R']>=.46
  if cell['kind']=='two_cluster' and cell['d']==1. and cell['angle']==36:assert abs(info['R']-.026)<.002 and abs(info['P']-.894)<.002
  if cell['kind']=='TDL':assert info['G']<=1e-6
  rec=dict(cell=cell['id'],**info,joint_min_eigenvalue=float(np.linalg.eigvalsh(joint).min()),factor_error=err)
  if cell['kind']=='CDL':
   ph=rng(seed,cell['namespace'],99).uniform(-np.pi,np.pi,(3,len(g['nu'])));fast=g53.synth(ph,g,g['doppler']);slow=np.einsum('nr,jr->nj',np.exp(1j*ph)*g['doppler'],g['kernel'],optimize=False).reshape(3,8,4,2)
   rec['fast_synthesis_error']=float(np.max(abs(fast-slow)));assert rec['fast_synthesis_error']<1e-12
  records.append(rec)
 # Independent empirical covariance, including properness, for each model family.
 emp=[]
 for ix in [4,14,20]:
  cell=C['cells'][ix];g=geometry(cell,seed);d=world(cell,seed,g);f=d['f'][:,0];b=d['b'][:,0]
  c00=np.einsum('bin,bjn->ij',f,f.conj())/(len(f)*2);c10=np.einsum('bin,bjn->ij',b,f.conj())/(len(f)*2)
  e0=float(np.linalg.norm(c00-g['rs'])/np.linalg.norm(g['rs']));e1=float(np.linalg.norm(c10-g['rt'])/np.linalg.norm(g['rs']));assert max(e0,e1)<.10
  # Finite-difference complex gradient of CE wrt encoder, regularization only on receiver.
  W=P.cn(rng(seed,cell['namespace'],97),(2,3))*.1;inp=d['inp'][:32,0];f=f[:32];noise=d['nf'][:32,0];w=np.full(cell['nr'],.8);lab=(inp[:,0]*inp[:,1]>0).astype(float)
  def fun(ww):
   y=np.einsum('bin,bn->bi',f,mm(inp,ww.T))+noise;return P.task(y,lab,w,-.4)
  _,delta,*_=fun(W);grad=np.einsum('bin,bi,bj->nj',f.conj(),delta,inp)/32
  fd=[]
  for part in [1,1j]:
   u=np.zeros_like(W);u[0,0]=part;h=1e-6;actual=(fun(W+h*u)[0].mean()-fun(W-h*u)[0].mean())/(2*h);expect=grad[0,0].real if part==1 else grad[0,0].imag;fd.append(abs(actual-expect))
  assert max(fd)<1e-7
  emp.append(dict(cell=cell['id'],C00_relative_error=e0,C10_error_over_C00=e1,finite_difference_errors=fd))
 dump(R/'results/numerical_audit.json',dict(passed=True,channel_checks=records,empirical_checks=emp))
 print('NUMERICAL_AUDIT_PASSED',flush=True)

def execute():
 freeze_check();numerical_audit();gate={}
 for cell in C['cells']:
  check_time();s=run_cell(cell,C['preflight_seeds'],'preflight');passed=s['arms']['CSI']['accuracy']['mean']>=.90
  gate[cell['id']]=dict(passed=passed,csi_accuracy=s['arms']['CSI']['accuracy']['mean'],all_available_arms_ran=True,missing=s['missing'],evidence=f"results/preflight/{cell['id']}/summary.json")
  dump(R/'results/preflight_gate.json',gate);print('GATE',cell['id'],passed,gate[cell['id']]['csi_accuracy'],flush=True)
 dump(R/'formal_start.json',dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),freeze_sha256=hashlib.sha256((R/'freeze.json').read_bytes()).hexdigest(),gate=gate))
 events=[];closed={};completed=[]
 for cell in C['cells']:
  check_time()
  if not gate[cell['id']]['passed']:
   events.append(dict(cell=cell['id'],action='skip_gate_failed'));dump(R/'results/stop_events.json',events);continue
  s=run_cell(cell,C['seeds'],'formal');completed.append(cell['id'])
  for line,reason in local_falsification(s).items():
   if line not in closed:
    closed[line]=cell['id'];events.append(dict(line=line,cell=cell['id'],action='close_falsified',reason=reason,time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    print('CLOSE_FALSIFIED',line,cell['id'],json.dumps(reason),flush=True)
  dump(R/'results/stop_events.json',events);dump(R/'results/progress.json',dict(completed=completed,closed=closed))
 print('EXPERIMENT_COMPLETE',len(completed),flush=True)

if __name__=='__main__':
 started=time.time();dump(R/'logs/environment.json',dict(started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),python=sys.version,numpy=np.__version__,host=platform.node(),threads=1,deadline=C['wall_deadline']))
 def timeout(*_):raise TimeoutError('Frozen six-hour overall wall deadline')
 signal.signal(signal.SIGALRM,timeout);signal.alarm(max(1,int(DEADLINE-time.time())))
 code=0
 try:execute()
 except BaseException:
  code=1;(R/f'logs/failure_{time.time_ns()}.txt').write_text(traceback.format_exc());traceback.print_exc()
 finally:
  dump(R/'logs/experiment_exit.json',dict(pid=os.getpid(),exit_code=code,elapsed_s=time.time()-started,cpu_s=time.process_time(),finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
 sys.exit(code)
