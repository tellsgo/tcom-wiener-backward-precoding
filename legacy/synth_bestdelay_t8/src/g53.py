"""G53 CDL A/C physical fixed-delay factorial verification."""
import os,sys
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
sys.dont_write_bytecode=True
import pathlib,json,time,hashlib,traceback,resource,signal,platform
import numpy as np
from scipy.optimize import brentq
import primitives as P
R=pathlib.Path(__file__).resolve().parents[1];C=json.loads((R/'configs/config.json').read_text());P.C=C
np.seterr(all='raise')
PROFILE_ID=0
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
def mm(a,b):return np.einsum('ij,jk->ik',a,b,optimize=False)
def rng(seed,stream):return np.random.default_rng(np.random.SeedSequence([seed,PROFILE_ID,stream]))
def root(a,inverse=False):
 v,u=np.linalg.eigh((a+a.conj().T)/2);assert v.min()>-1e-9
 if inverse:assert v.min()>1e-10
 return mm(u*(1/np.sqrt(v) if inverse else np.sqrt(np.maximum(v,0))),u.conj().T)
def freeze_check(name):
 for p,h in json.loads((R/name).read_text())['hashes'].items():assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p

def diagnostic(r,t):
 a=np.linalg.solve(r.T,t.T).T;b=mm(mm(root(r,True),t),root(r,True))
 innovation=r-mm(mm(a,r),a.conj().T);sv=np.linalg.svd(a,compute_uv=False);bsv=np.linalg.svd(b,compute_uv=False)
 joint=np.block([[r,t.conj().T],[t,r]])
 z=np.trace(t)/np.trace(r)
 return dict(rho_real=float(z.real),rho_imag=float(z.imag),rho_abs=float(abs(z)),sigma_max_A=float(sv[0]),singular_values_A=sv.tolist(),singular_values_whitened=bsv.tolist(),sigma_max_C00=float(np.linalg.norm(r,2)),sigma_max_C10=float(np.linalg.norm(t,2)),rank_A=int(np.linalg.matrix_rank(a)),joint_min_eigenvalue=float(np.linalg.eigvalsh(joint).min()),innovation_eigenvalues=np.linalg.eigvalsh(innovation).tolist(),innovation_fraction=float(np.trace(innovation).real/np.trace(r).real),A=a)


def quant(z,bound):
 def q(x):return np.rint((np.clip(x,-bound,bound)+bound)/(2*bound)*65535)/65535*2*bound-bound
 return q(z.real)+1j*q(z.imag)
def calibrate(d,g):
 f=quant(d['cf'],4);b=d['cb'];den=len(f)*8*2
 rr=np.einsum('bkin,bkjn->ij',f,f.conj(),optimize=False)/den-.01*np.eye(4)
 cross=np.einsum('bkin,bkjn->ij',b,f.conj(),optimize=False)/den
 val,u=np.linalg.eigh((rr+rr.conj().T)/2+.02*np.eye(4));reg=mm(u*np.maximum(val,.02),u.conj().T)
 ah=np.linalg.solve(reg.T,cross.T).T;u,sv,vh=np.linalg.svd(ah);m=mm(u,vh);u,_,vh=np.linalg.svd(quant(m,32));m=mm(u,vh)
 c10=g['rt'] if 'rt' in g else g['timecov'][1,0]*g['rs'];rb=np.trace(mm(c10.conj().T,m))/4
 return m,dict(Ahat=ah,M=m,C00hat=rr,C10hat=cross),dict(singular_values=sv.tolist(),rho_corrected_real=float(rb.real),rho_corrected_imag=float(rb.imag),unitarity_error=float(np.linalg.norm(mm(m.conj().T,m)-np.eye(4))),pilot_clips=int((abs(d['cf'].real)>4).sum()+(abs(d['cf'].imag)>4).sum()))
def initial(seed):
 w=P.cn(rng(seed,5),(2,3));return .4*w/np.linalg.norm(w),np.full(4,.8),-.4
def evaluate(d,k,W,w,b):
 inp=d['ti'][:,k];x=np.einsum('bi,ni->bn',inp,W);y=np.einsum('bmn,bn->bm',d['tf'][:,k],x)+d['tn'][:,k]
 lab=(inp[:,0]*inp[:,1]>0).astype(float);loss,_,_,_,prob=P.task(y,lab,w,b)
 return dict(ce=float(loss.mean()),accuracy=float(np.mean((prob>=.5)==lab)))
def train(d,k,seed,arm,m):
 W,w,b=initial(seed);aw=P.Adam(W.shape,complex);ar=P.Adam((5,),float);trace=[];reverse_energy=0.;max_tx=0.;n=C['train_samples'];bound=16.
 key='bneg' if arm.endswith('neg_flip') else 'bpos' if arm.endswith('pos2') else 'b'
 for start in range(0,n,32):
  ix=slice(start,start+32);inp=d['inp'][ix,k];lab=(inp[:,0]*inp[:,1]>0).astype(float);x=np.einsum('bi,ni->bn',inp,W)
  max_tx=max(max_tx,float(np.max(np.sum(abs(x)**2,axis=1))));assert max_tx<=1+1e-10
  f=d['f'][ix,k];y=np.einsum('bmn,bn->bm',f,x)+d['nf'][ix,k];loss,s,gw,gb,_=P.task(y,lab,w,b)
  if arm.endswith('CSI'):gx=np.einsum('bmn,bm->bn',f.conj(),s)
  else:
   ss=np.einsum('bm,jm->bj',s,m);norms=np.linalg.norm(ss,axis=1);assert norms.max()<bound+1e-10
   tx=ss/np.maximum(norms,1e-15)[:,None];gain=np.rint(np.clip(norms,0,bound)/bound*65535)/65535*bound
   assert np.max(np.sum(abs(tx)**2,axis=1))<=1+1e-10;reverse_energy+=float(np.sum(abs(tx)**2))
   gx=(np.einsum('bmn,bm->bn',d[key][ix,k].conj(),tx)+d['nb'][ix,k])*gain[:,None]
  grad=np.einsum('bn,bi->ni',gx,inp)/len(inp);W=aw.step(W,grad,.025);W*=min(1,1/np.sqrt(3)/max(np.linalg.norm(W),1e-15))
  pars=np.clip(ar.step(np.r_[w,b],np.r_[gw,gb],.06),-4,4);w=pars[:4];b=float(pars[4]);assert np.isfinite(W).all() and np.isfinite(pars).all()
  if start%640==0 or start+32==n:trace.append(dict(step=start//32+1,ce=float(loss.mean()),encoder_norm=float(np.linalg.norm(W))))
 return dict(seed=seed,tone=k,arm=arm,**evaluate(d,k,W,w,b),trace=trace,max_tx_energy=max_tx,mean_reverse_energy=reverse_energy/n,final_W_real=W.real.tolist(),final_W_imag=W.imag.tolist(),final_w=w.tolist(),final_b=b,training_samples=n,updates=120,pilot_pairs=64 if arm.endswith('polar_64') else 0,seed_norm_feedback_bits=0 if arm.endswith('CSI') else 16*n)

def geometry(seed,profile):
 global PROFILE_ID
 PROFILE_ID={'A':1,'B':2,'C':3}[profile]
 spec=C['profiles'][profile];table=np.array(spec['table']);nc=len(table);nr=nc*20
 angles=table[:,3:,None]+np.array(spec['spreads'])[None,:,None]*np.array(C['ray_offsets']);rr=rng(seed,1)
 perms=np.zeros((nc,4,20),int)
 for n in range(nc):
  for col in range(4):
   perm=np.arange(20) if col==1 else rr.permutation(20);perms[n,col]=perm;angles[n,col]=angles[n,col,perm]
 angles[:,[2,3]]=np.mod(angles[:,[2,3]],360);angles[:,[2,3]]=np.where(angles[:,[2,3]]>180,360-angles[:,[2,3]],angles[:,[2,3]])
 rad=np.deg2rad(angles);aod,aoa,zod,zoa=[rad[:,i,:].reshape(-1) for i in range(4)]
 rxdir=np.stack([np.sin(zoa)*np.cos(aoa),np.sin(zoa)*np.sin(aoa),np.cos(zoa)],1)
 txdir=np.stack([np.sin(zod)*np.cos(aod),np.sin(zod)*np.sin(aod),np.cos(zod)],1)
 ar=np.exp(1j*np.pi*np.arange(4)[:,None]*rxdir[:,1]);at=np.exp(1j*np.pi*np.arange(2)[:,None]*txdir[:,1])
 p=10**(table[:,2]/10);p/=p.sum();pr=np.repeat(p/20,20);nu=rxdir[:,0]
 rs=mm(ar*pr,ar.conj().T);tau=np.repeat(table[:,1]*C['delay_spread_s'],20)
 phase=np.exp(-2j*np.pi*(np.arange(8)-3.5)[:,None]*1e6*tau)
 kernel=np.einsum('kr,ir,jr,r->kijr',phase,ar,at,np.sqrt(pr)).reshape(64,nr)
 steering=np.einsum('ir,jr->ijr',ar,at).reshape(8,nr);fullr=mm(steering*pr,steering.conj().T)
 return dict(rs=rs,ar=ar,at=at,pr=pr,nu=nu,tau=tau,kernel=kernel,angles_deg=angles,permutations=perms,rxdir=rxdir,txdir=txdir,steering=steering,fullr=fullr)

def aged(g,v):
 fd=v/3.6*C['frequency_hz']/C['light_speed'];d0=fd*C['backhaul_s'];nu=g['nu'];pr=g['pr'];ar=g['ar']
 dop=np.exp(2j*np.pi*d0*nu);rt=mm(ar*(pr*dop),ar.conj().T);info=diagnostic(g['rs'],rt);aa=info.pop('A')
 fullcross=mm(g['steering']*(pr*dop),g['steering'].conj().T);fi=diagnostic(g['fullr'],fullcross);fi.pop('A')
 scalar=np.trace(rt)/np.trace(g['rs']);sep=float(np.linalg.norm(rt-scalar*g['rs'])/np.linalg.norm(rt))
 info.update(speed_kmh=v,doppler_hz=fd,d_lambda=d0,delay_s=C['backhaul_s'],separability_residual=sep,full_vector=fi,left_crosscov_mismatch=float(np.linalg.norm(fullcross-mm(np.kron(aa,np.eye(2)),g['fullr']))/np.linalg.norm(fullcross)))
 return dict(**g,rt=rt,doppler=dop,A=aa,info=info)

def wait_geometry(g):
 nu=g['nu'];pr=g['pr'];d0=g['info']['d_lambda']
 def rho(d):return float(np.sum(pr*np.cos(2*np.pi*d*nu)))
 def deriv(d):return float(-2*np.pi*np.sum(pr*nu*np.sin(2*np.pi*d*nu)))
 grid=np.linspace(d0,d0+C['wait_search_extra_lambda'],C['wait_search_points']);der=np.array([deriv(d) for d in grid]);ix=np.where((der[:-1]<0)&(der[1:]>=0))[0]
 roots=[brentq(deriv,grid[i],grid[i+1],xtol=1e-13) for i in ix];valid=[d for d in roots if rho(d)<0]
 if not valid:return dict(available=False,roots=roots)
 d=valid[0];dop=np.exp(2j*np.pi*d*nu);rt=mm(g['ar']*(g['pr']*dop),g['ar'].conj().T);info=diagnostic(g['rs'],rt);info.pop('A')
 return dict(available=True,d_lambda=d,extra_wait_s=(d-d0)/g['info']['doppler_hz'],total_delay_s=d/g['info']['doppler_hz'],roots=roots,**info)

def synth(ph,g,dop=None):
 z=np.exp(1j*ph)
 if dop is not None:z=z*dop
 return mm(z,g['kernel'].T).reshape(len(ph),8,4,2)

def world(seed,profile,stage):
 dest=R/'results'/stage/profile;dest.mkdir(parents=True,exist_ok=True);g=geometry(seed,profile);p=dest/f'raw_{seed}.npz'
 if p.exists():
  with np.load(p) as z:d={k:z[k] for k in z.files}
  return d,g,dest
 rr=rng(seed,2);tr=rng(seed,3);cr=rng(seed,4);n=C['train_samples'];nt=C['test_samples'];nr=len(g['nu'])
 ph=rr.uniform(-np.pi,np.pi,(n,nr));tph=tr.uniform(-np.pi,np.pi,(nt,nr));cph=cr.uniform(-np.pi,np.pi,(64,nr))
 f=synth(ph,g);tf=synth(tph,g);cf=synth(cph,g)+.1*P.cn(cr,(64,8,4,2));pilot_back_noise=.1*P.cn(cr,(64,8,4,2))
 d=dict(train_phases=ph,test_phases=tph,pilot_phases=cph,f=f,tf=tf,cf=cf,pilot_back_noise=pilot_back_noise,inp=rr.choice([-1.,1.],(n,8,3)),nf=.1*P.cn(rr,(n,8,4)),nb=.03*P.cn(rr,(n,8,2)),ti=tr.choice([-1.,1.],(nt,8,3)),tn=.1*P.cn(tr,(nt,8,4)))
 for v in C['speeds_kmh']:
  gv=aged(g,v);d[f'b{v}']=synth(ph,g,gv['doppler']);d[f'cb{v}']=synth(cph,g,gv['doppler'])+pilot_back_noise
  dump(dest/f'geometry_{seed}_v{v}.json',gv['info'])
 np.savez_compressed(p,**d);np.savez(dest/f'geometry_{seed}.npz',**g)
 return d,g,dest

def run_cell(stage,profile,v,seeds,arms):
 rows=[]
 for seed in seeds:
  d,g,dest=world(seed,profile,stage);gv=aged(g,v);d['b']=d[f'b{v}'];d['cb']=d[f'cb{v}'];m=np.eye(4)
  if 'polar_64' in arms:
   m,cal,info=calibrate(d,gv);np.savez(dest/f'calibration_{seed}_v{v}.npz',**cal);dump(dest/f'calibration_{seed}_v{v}.json',info)
  if 'time_wait' in arms:
   wi=wait_geometry(gv);dump(dest/f'wait_{seed}_v{v}.json',wi)
   if not wi['available']:raise ValueError(f'No accessible negative minimum {profile} {v} seed {seed}')
   d['bneg']=synth(d['train_phases'],g,np.exp(2j*np.pi*wi['d_lambda']*g['nu']))
   np.savez_compressed(dest/f'wait_raw_{seed}_v{v}.npz',bneg=d['bneg'])
  sr=[]
  for arm in arms:
   M=m if arm=='polar_64' else -np.eye(4) if arm=='time_wait' else np.eye(4)
   internal='wait_neg_flip' if arm=='time_wait' else arm
   for k in range(8):
    row=train(d,k,seed,internal,M);row.update(arm=arm,profile=profile,speed_kmh=v,stage=stage);sr.append(row)
  with (R/'results'/stage/'rows.jsonl').open('a') as f:
   for row in sr:f.write(json.dumps(row)+'\n')
  rows+=sr;print(json.dumps(dict(stage=stage,profile=profile,v=v,seed=seed,summary=means(sr))),flush=True)
 return rows

def means(rows):return {m:{k:float(np.mean([r[k] for r in rows if r['arm']==m])) for k in ['ce','accuracy']} for m in sorted(set(r['arm'] for r in rows))}
def stat(x):
 x=np.array(x);rr=np.random.default_rng(C['bootstrap_seed']);ix=rr.integers(0,len(x),(20000,len(x)));return dict(mean=float(x.mean()),ci95=np.quantile(x[ix].mean(1),[.025,.975]).tolist(),per_seed=x.tolist())
def vectors(rows,profile=None,speed=None):
 selected=[r for r in rows if (profile is None or r['profile']==profile) and (speed is None or r['speed_kmh']==speed)]
 return {arm:{metric:np.array([np.mean([r[metric] for r in selected if r['seed']==s and r['arm']==arm]) for s in C['seeds']]) for metric in ['ce','accuracy']} for arm in set(r['arm'] for r in selected)}
def judge(v,line):
 p=v['polar_64']
 if line=='G53.1':
  a=p['accuracy'];gap=p['ce']-v['CSI']['ce'];return dict(falsified=bool(a.mean()<.85 or gap.mean()>.06),supported=bool(a.mean()>=.90 and gap.mean()<=.05),accuracy=stat(a),ce_gap=stat(gap))
 if line=='G53.2':
  gain=p['accuracy']-v['S0']['accuracy'];ce=v['S0']['ce']-p['ce'];return dict(falsified=bool(gain.mean()<.15),supported=bool(gain.mean()>=.25 and ce.mean()>=.25),accuracy_gain=stat(gain),ce_gain=stat(ce))
 gap=p['ce']-v['time_wait']['ce'];gain=p['accuracy']-v['time_wait']['accuracy'];return dict(falsified=bool(gap.mean()>.05),supported=bool(gap.mean()<=.03 and gain.mean()>=0),ce_gap=stat(gap),accuracy_difference=stat(gain))

def preflight():
 freeze_check('precheck_freeze.json');gate={}
 for profile in ['A','C']:
  for v in C['speeds_kmh']:
   rows=run_cell('preflight',profile,v,C['preflight_seeds'],['S0','CSI']);s=means(rows);delta=s['S0']['ce']-s['CSI']['ce']
   gate[f'{profile}{v}']=dict(passed=bool(delta>=.10),delta_ce=delta,summary=s);dump(R/'results/preflight_gate.json',gate)
 print('PRECHECK_COMPLETE',json.dumps(gate),flush=True)

def formal():
 freeze_check('formal_freeze.json');gate=json.loads((R/'results/preflight_gate.json').read_text());rows=[];events=[];closed=set();dec={};done=set()
 for profile in ['A','C']:
  for v in C['speeds_kmh']:
   cell=f'{profile}{v}'
   if not gate[cell]['passed']:events.append(dict(cell=cell,action='skip_gate_failed'));dump(R/'results/stop_events.json',events);continue
   if len(closed)==3:events.append(dict(cell=cell,action='skip_all_lines_closed'));break
   rows+=run_cell('formal',profile,v,C['seeds'],['S0','CSI','polar_64']);done.add(cell)
   for line,dimension,complete in [('G53.1',profile,all(f'{profile}{vv}' in done for vv in C['speeds_kmh'])),('G53.2',v,all(f'{pp}{v}' in done for pp in ['A','C']))]:
    if line not in closed and complete:
     x=judge(vectors(rows,profile=profile) if line=='G53.1' else vectors(rows,speed=v),line);dec.setdefault(line,{})[str(dimension)]=x
     if x['falsified']:closed.add(line);events.append(dict(line=line,dimension=dimension,action='close_falsified',decision=x,time=time.time()))
     elif len(dec[line])==2:closed.add(line);events.append(dict(line=line,action='close_complete',time=time.time()))
   dump(R/'results/primary.json',dec);dump(R/'results/stop_events.json',events)
   if 'G53.3' not in closed:
    # Check finite time policy before spending any learning on that cell.
    available=all(wait_geometry(aged(geometry(s,profile),v))['available'] for s in C['seeds'])
    if not available:
     dec.setdefault('G53.3',{})[cell]=dict(available=False);events.append(dict(line='G53.3',cell=cell,action='skip_no_wait_minimum'))
    else:
     rows+=run_cell('formal',profile,v,C['seeds'],['time_wait']);x=judge(vectors(rows,profile=profile,speed=v),'G53.3');dec.setdefault('G53.3',{})[cell]=x
     if x['falsified']:closed.add('G53.3');events.append(dict(line='G53.3',cell=cell,action='close_falsified',decision=x,time=time.time()))
     elif len(dec['G53.3'])==4:closed.add('G53.3');events.append(dict(line='G53.3',action='close_complete',time=time.time()))
   dump(R/'results/primary.json',dec);dump(R/'results/stop_events.json',events)
 dump(R/'results/all_runs.json',rows);print('FORMAL_COMPLETE',len(rows),json.dumps(dec),flush=True)

if __name__=='__main__':
 resource.setrlimit(resource.RLIMIT_CPU,(1800,1800));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('frozen 1800s wall cap')));signal.alarm(1800)
 stage=sys.argv[1];t=time.time();dump(R/f'logs/environment_{stage}.json',dict(started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),python=sys.version,numpy=np.__version__,pid=os.getpid(),host=platform.node(),threads=1))
 try:preflight() if stage=='preflight' else formal()
 except BaseException:(R/f'logs/{stage}_failure_{time.time_ns()}.txt').write_text(traceback.format_exc());raise
 finally:dump(R/f'logs/runtime_{stage}.json',dict(pid=os.getpid(),elapsed_s=time.time()-t,cpu_s=time.process_time()))
