"""G41: exact joint Gaussian TDL, explicit 3GPP CDL rays, paired learning."""
import os,sys
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
sys.dont_write_bytecode=True
import pathlib,json,time,hashlib,traceback,resource,signal,platform
import numpy as np
from scipy.special import j0,jn_zeros
from scipy.optimize import brentq
import primitives as P
R=pathlib.Path(__file__).resolve().parents[1];C=json.loads((R/'configs/config.json').read_text());P.C=C
np.seterr(all='raise')
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
def mm(a,b):return np.einsum('ij,jk->ik',a,b,optimize=False)
def rng(seed,stream):return np.random.default_rng(np.random.SeedSequence([seed,stream]))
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

def tdl_geo():
 theta=np.arange(4096)*2*np.pi/4096;w=np.exp(2*np.cos(theta-np.deg2rad(35)));w=.3*w/w.sum()+.7/4096
 steer=np.exp(-1j*np.pi*np.arange(4)[:,None]*np.cos(theta));rs=mm(steer*w,steer.conj().T)
 prof=C['tdl'];p=10**(np.array(prof['power_db'])/10);p/=p.sum();tau=np.array(prof['delays'])*C['delay_spread_s'];freq=(np.arange(8)-3.5)*1e6
 phase=np.exp(-2j*np.pi*freq[:,None]*tau);rf=mm(phase*p,phase.conj().T);cov=np.kron(rf,rs)
 times=np.array([0,float(jn_zeros(0,1)[0]/(2*np.pi)),.61,1.12]);rt=j0(2*np.pi*(times[:,None]-times))
 info={}
 for key,i in [('zero',1),('negative',2),('positive2',3)]:
  dd=diagnostic(rs,rt[i,0]*rs);dd.pop('A');info[key]=dict(d_lambda=float(times[i]),delay_s=float(times[i]/C['doppler_hz']),**dd)
 return dict(rs=rs,cov=cov,fac=root(cov),times=times,timecov=rt,timefac=root(rt),phase=phase,p=p,tau=tau,info=info)

def cdl_geo(seed,root_index):
 table=np.array(C['cdl_table']);off=np.array(C['ray_offsets']);rr=rng(seed,1)
 angles=table[:,3:,None]+np.array(C['spreads'])[None,:,None]*off
 # AOA stays ordered. Independent permutations implement the three random couplings.
 permutations=np.zeros((23,4,20),int)
 for n in range(23):
  for col in range(4):
   perm=np.arange(20) if col==1 else rr.permutation(20);permutations[n,col]=perm;angles[n,col]=angles[n,col,perm]
 # Zenith wrap as specified. Azimuth wraps are equivalent in sine/cosine.
 angles[:,[2,3]]=np.mod(angles[:,[2,3]],360);angles[:,[2,3]]=np.where(angles[:,[2,3]]>180,360-angles[:,[2,3]],angles[:,[2,3]])
 ang=np.deg2rad(angles);aod,aoa,zod,zoa=[ang[:,i,:].reshape(-1) for i in range(4)]
 rxdir=np.stack([np.sin(zoa)*np.cos(aoa),np.sin(zoa)*np.sin(aoa),np.cos(zoa)],1)
 txdir=np.stack([np.sin(zod)*np.cos(aod),np.sin(zod)*np.sin(aod),np.cos(zod)],1)
 ar=np.exp(1j*np.pi*np.arange(4)[:,None]*rxdir[:,1]);at=np.exp(1j*np.pi*np.arange(2)[:,None]*txdir[:,1])
 p=10**(table[:,2]/10);p/=p.sum();pr=np.repeat(p/20,20);nu=rxdir[:,0]
 def realrho(d):return float(np.sum(pr*np.cos(2*np.pi*d*nu)))
 grid=np.linspace(0,3,3001);vals=np.array([realrho(d) for d in grid]);brackets=np.where(vals[:-1]*vals[1:]<0)[0]
 roots=[brentq(realrho,grid[i],grid[i+1],xtol=1e-14) for i in brackets]
 if len(roots)<root_index:raise ValueError('Frozen CDL root not present')
 d=roots[root_index-1];doppler=np.exp(2j*np.pi*d*nu)
 rs=mm(ar*pr,ar.conj().T);rt=mm(ar*(pr*doppler),ar.conj().T)
 info=diagnostic(rs,rt);A=info.pop('A')
 # Complete narrowband vector covariance; do not assume independent Tx columns.
 steering=np.einsum('ir,jr->ijr',ar,at).reshape(8,460)
 fullr=mm(steering*pr,steering.conj().T);fullt=mm(steering*(pr*doppler),steering.conj().T)
 fullinfo=diagnostic(fullr,fullt);fullA=fullinfo.pop('A')
 left=np.kron(A,np.eye(2));mismatch=float(np.linalg.norm(fullt-mm(left,fullr))/np.linalg.norm(fullt))
 freq=(np.arange(8)-3.5)*1e6;tau=np.repeat(table[:,1]*C['delay_spread_s'],20)
 phase=np.exp(-2j*np.pi*freq[:,None]*tau)
 kernel=np.einsum('kr,ir,jr,r->kijr',phase,ar,at,np.sqrt(pr)).reshape(64,460)
 info.update(d_lambda=d,delay_s=d/C['doppler_hz'],root_index=root_index,roots_in_fixed_interval=roots,full_vector_diagnostic=fullinfo,left_model_crosscov_relative_mismatch=mismatch,cluster_count=23,rays_per_cluster=20,xpr_db=10,model='CDL-A single co-polar omnidirectional specialization',doppler_per_ray_shared_across_elements=True)
 return dict(rs=rs,rt=rt,A=A,fullr=fullr,fullt=fullt,fullA=fullA,angles_deg=angles,permutations=permutations,rxdir=rxdir,txdir=txdir,ar=ar,at=at,pr=pr,nu=nu,tau=tau,kernel=kernel,doppler=doppler,info=info)

def tdl_draw(rr,n,g,all_times):
 if all_times:
  z=P.cn(rr,(n,4,2,32));sp=np.einsum('ntir,jr->ntij',z,g['fac'],optimize=False)
  out=np.einsum('ts,nsir->ntir',g['timefac'],sp,optimize=False)
  return out.reshape(n,4,2,8,4).transpose(0,1,3,4,2)
 z=P.cn(rr,(n,2,32));return np.einsum('nir,jr->nij',z,g['fac'],optimize=False).reshape(n,2,8,4).transpose(0,2,3,1)

def cdl_draw(rr,n,g,backward):
 # Four standard polarisation phases; only theta-theta couples to chosen antennas.
 phases=rr.uniform(-np.pi,np.pi,(n,460,4));phasor=np.exp(1j*phases[:,:,0]);f=np.einsum('nr,jr->nj',phasor,g['kernel'],optimize=False).reshape(n,8,4,2)
 b=np.einsum('nr,jr->nj',phasor*g['doppler'],g['kernel'],optimize=False).reshape(n,8,4,2) if backward else None
 return f,b,phases

def data(seed,profile,g,dest,full):
 dest.mkdir(parents=True,exist_ok=True);rr=rng(seed,2);n=C['train_samples'];cr=rng(seed,4);tr=rng(seed,3)
 if profile=='TDL':
  both=tdl_draw(rr,n,g,True);f=both[:,0];b=both[:,1];bn=both[:,2];bp=both[:,3]
  cal=tdl_draw(cr,64,g,True);cf=cal[:,0];cb=cal[:,1];tf=tdl_draw(tr,C['test_samples'],g,False);extra={}
 else:
  f,b,ph=cdl_draw(rr,n,g,True);cf,cb,cph=cdl_draw(cr,64,g,True);tf,_,tph=cdl_draw(tr,C['test_samples'],g,False)
  # Save generating phases as direct ray-level raw evidence.
  extra=dict(train_phases=ph,pilot_phases=cph,test_phases=tph)
  bn=bp=np.empty((0,))
 inp=rr.choice([-1.,1.],(n,8,3));nf=.1*P.cn(rr,(n,8,4));nb=.03*P.cn(rr,(n,8,2))
 ti=tr.choice([-1.,1.],(C['test_samples'],8,3));tn=.1*P.cn(tr,(len(ti),8,4))
 cf=cf+.1*P.cn(cr,cf.shape);cb=cb+.1*P.cn(cr,cb.shape)
 dd=dict(f=f,b=b,inp=inp,nf=nf,nb=nb,ti=ti,tf=tf,tn=tn,cf=cf,cb=cb)
 if full and profile=='TDL':dd.update(bneg=bn,bpos=bp)
 # np.savez uses no external temp/cache and retains raw float64 values.
 np.savez_compressed(dest/f'raw_{seed}.npz',**dd,**extra)
 arrays={k:v for k,v in g.items() if isinstance(v,np.ndarray)};np.savez(dest/f'geometry_{seed}.npz',**arrays);dump(dest/f'geometry_{seed}.json',g['info'])
 return dd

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
def means(rows):return {m:{k:float(np.mean([r[k] for r in rows if r['arm']==m])) for k in ['ce','accuracy']} for m in sorted(set(r['arm'] for r in rows))}
def stat(v):
 v=np.array(v);ix=rng(C['bootstrap_seed'],9).integers(0,len(v),(20000,len(v)));return dict(mean=float(v.mean()),ci95=np.quantile(v[ix].mean(1),[.025,.975]).tolist(),per_seed=v.tolist())
def summarize(rows):
 by={m:{k:np.array([np.mean([r[k] for r in rows if r['arm']==m and r['seed']==seed]) for seed in C['seeds']]) for k in ['ce','accuracy']} for m in set(r['arm'] for r in rows)}
 out={m:{k:stat(v) for k,v in b.items()} for m,b in by.items()};dec={}
 if 'TDL_polar_64' in by:
  b=by['TDL_polar_64'];acc=b['accuracy'].mean();gain=by['TDL_S0']['ce']-b['ce'];dec['G41.1']=dict(falsified=bool(acc>=.80 or gain.mean()>=.15),supported=bool(acc<=.65 and gain.mean()<.10),accuracy=stat(b['accuracy']),ce_gain=stat(gain))
 if 'TDL_wait_pos2' in by and 'TDL_wait_neg_flip' in by:
  aa=['TDL_wait_neg_flip','TDL_wait_pos2'];acc=[by[a]['accuracy'].mean() for a in aa];gaps=[by[a]['ce']-by['TDL_CSI']['ce'] for a in aa]
  dec['G41.2']=dict(falsified=bool(all(a<.85 for a in acc) or all(g.mean()>.08 for g in gaps)),supported=bool(any(a>=.90 and g.mean()<=.05 for a,g in zip(acc,gaps))),stronger_any_CE_reading_falsified=bool(all(a<.85 for a in acc) or any(g.mean()>.08 for g in gaps)),ce_gaps={a:stat(g) for a,g in zip(aa,gaps)})
 if 'CDL_polar_64' in by:
  b=by['CDL_polar_64'];gap=b['ce']-by['CDL_CSI']['ce'];dec['G41.3']=dict(falsified=bool(b['accuracy'].mean()<.85 or gap.mean()>.08),supported=bool(b['accuracy'].mean()>=.90 and gap.mean()<=.05),accuracy=stat(b['accuracy']),ce_gap=stat(gap))
 return dict(summary=out,decisions=dec)
def run_arms(stage,profile,candidate,seeds,arms,full):
 dest=R/'results'/stage/profile/f'candidate_{candidate}';dest.mkdir(parents=True,exist_ok=True);rows=[]
 for seed in seeds:
  g=tdl_geo() if profile=='TDL' else cdl_geo(seed,candidate)
  raw=dest/f'raw_{seed}.npz'
  if raw.exists():
   with np.load(raw) as z:d={k:z[k] for k in z.files if not k.endswith('phases')}
  else:d=data(seed,profile,g,dest,full)
  if any(a.endswith('polar_64') for a in arms):
   m,cal,info=calibrate(d,g);np.savez(dest/f'calibration_{seed}.npz',**cal);dump(dest/f'calibration_{seed}.json',info)
  sr=[]
  for arm in arms:
   M=m if arm.endswith('polar_64') else -np.eye(4) if arm.endswith('neg_flip') else np.eye(4)
   sr.extend(train(d,k,seed,arm,M) for k in range(8))
  with (dest/'rows.jsonl').open('a') as fp:
   for row in sr:fp.write(json.dumps(row)+'\n')
  rows.extend(sr);print(json.dumps(dict(stage=stage,profile=profile,candidate=candidate,seed=seed,summary=means(sr))),flush=True)
 return rows

def preflight():
 freeze_check('preflight_freeze.json');records={}
 rows=run_arms('preflight','TDL',1,C['preflight_seeds'],['TDL_S0','TDL_CSI'],False);s=means(rows)
 records['TDL']=dict(passed=s['TDL_S0']['accuracy']<=.70 and s['TDL_CSI']['accuracy']>=.90,selected=1,summary=s)
 dump(R/'results/preflight_gate.json',records)
 attempts=[]
 for candidate in C['cdl_candidates']:
  try:
   rows=run_arms('preflight','CDL',candidate,C['preflight_seeds'],['CDL_S0','CDL_CSI'],False);s=means(rows);passed=s['CDL_S0']['accuracy']<=.70 and s['CDL_CSI']['accuracy']>=.90
   attempts.append(dict(candidate=candidate,passed=passed,summary=s))
  except ValueError as e:passed=False;attempts.append(dict(candidate=candidate,passed=False,error=str(e)));(R/f'logs/preflight_candidate_{candidate}_failure.txt').write_text(traceback.format_exc())
  records['CDL']=dict(passed=passed,selected=candidate if passed else None,attempts=attempts);dump(R/'results/preflight_gate.json',records)
  if passed:break
 print('PREFLIGHT_COMPLETE',json.dumps(records),flush=True)
def formal():
 freeze_check('formal_freeze.json');gate=json.loads((R/'results/preflight_gate.json').read_text());rows=[];events=[]
 for profile,groups in [('TDL',[['TDL_S0','TDL_CSI'],['TDL_polar_64'],['TDL_wait_neg_flip','TDL_wait_pos2']]),('CDL',[['CDL_S0','CDL_CSI'],['CDL_polar_64']])]:
  if not gate[profile]['passed']:events.append(dict(profile=profile,action='stop_gate_failed'));continue
  for arms in groups:
   rows+=run_arms('formal',profile,gate[profile]['selected'],C['seeds'],arms,True)
   summary=summarize(rows);dump(R/'results/primary.json',summary)
   known={e.get('line') for e in events}
   for line,d in summary['decisions'].items():
    if line not in known:events.append(dict(line=line,action='close_falsified' if d['falsified'] else 'close_completed',decision=d,time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
   dump(R/'results/stop_events.json',events)
 dump(R/'results/all_runs.json',rows);print('FORMAL_COMPLETE',len(rows),flush=True)
if __name__=='__main__':
 resource.setrlimit(resource.RLIMIT_CPU,(1800,1800));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('frozen wall cap')));signal.alarm(1800)
 stage=sys.argv[1];t=time.time();dump(R/f'logs/environment_{stage}.json',dict(started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),python=sys.version,numpy=np.__version__,pid=os.getpid(),host=platform.node(),threads=1))
 try:preflight() if stage=='preflight' else formal()
 except BaseException:(R/f'logs/{stage}_failure_{time.time_ns()}.txt').write_text(traceback.format_exc());raise
 finally:dump(R/f'logs/runtime_{stage}.json',dict(pid=os.getpid(),elapsed_s=time.time()-t,cpu_s=time.process_time()))
