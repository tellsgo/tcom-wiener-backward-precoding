import sys,pathlib,json,time,hashlib,platform,traceback
R=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'shared/src'))
import experiment as E
import numpy as np
K=E.K;P=R/'V4';E.freeze('V4');t=time.time();rows=[];checks=[]
def cross(grid,values):
 for i in range(len(grid)-1):
  if values[i]>0 and values[i+1]<=0:return float(grid[i]+(grid[i+1]-grid[i])*values[i]/(values[i]-values[i+1]))
 return None
def calc(s,kind):
 g0=E.geo('broad',0);rr=np.random.default_rng(np.random.SeedSequence([s,204]));inp=rr.choice([-1.,1.],(8192,3));labels=(inp[:,0]*inp[:,1]>0).astype(float)
 f=np.einsum('ij,bjn->bin',g0['root'],K.cn(rr,(8192,3,2)));noise=.1*K.cn(rr,(8192,3));W,w,b=K.initial(s)
 real=kind.startswith('real');normalized=kind.endswith('normalized')
 if real:W=W.real;W=W/np.linalg.norm(W)*.4
 def forward(ww):
  zz=K.mv(ww,inp);return zz/np.linalg.norm(zz,axis=1)[:,None] if normalized else zz
 x=forward(W);z=K.mv(W,inp)
 def pull(gx):
  if normalized:gx=(gx-x*np.sum((x.conj()*gx).real,axis=1)[:,None])/np.linalg.norm(z,axis=1)[:,None]
  ret=K.pgrad(gx,inp);return ret.real if real else ret
 y=np.einsum('bmn,bn->bm',f,x)+noise;_,delta,_,_,_=K.task(y,labels,w,b);gx=K.pb(f,delta);u=pull(gx);v=pull(-1j*gx)
 A=np.vdot(u,u).real;B=np.vdot(u,v).real;c=A+1j*B
 errs=[]
 for ix in np.ndindex(W.shape):
  for part in ([1] if real else [1,1j]):
   dw=np.zeros_like(W);dw[ix]=part
   def loss(ww):return K.task(np.einsum('bmn,bn->bm',f,forward(ww))+noise,labels,w,b)[0].mean()
   fd=(loss(W+1e-6*dw)-loss(W-1e-6*dw))/(2e-6);errs.append(abs(fd-np.vdot(u,dw).real))
 assert max(errs)<1e-7
 ph=np.arange(181)*np.pi/180;sv=[];relative=[]
 for phi in ph:
  rho=np.exp(1j*phi);ret=pull(rho.conjugate()*gx);dot=np.vdot(u,ret).real;pred=(rho.conjugate()*c).real;sv.append(dot);relative.append(abs(dot-pred)/max(A,1e-30))
 assert max(relative)<1e-10
 ds=np.round(np.arange(.2,.501,.01),2);vals=[];preds=[];cosines=[];phases=[]
 for d in ds:
  g=E.geo('broad',float(d));seed=K.mv(g['a'].conj().T,delta);est=pull(K.pb(f,seed));dot=np.vdot(u,est).real;vals.append(float(dot));preds.append(float((g['alpha'].conjugate()*c).real));cosines.append(float(dot/(np.linalg.norm(u)*np.linalg.norm(est))));phases.append(g['info']['phase_degrees'])
 return dict(seed=s,kind=kind,c=E.pack(c),c_phase_degrees=float(np.angle(c,deg=True)),scalar_phase_boundary_degrees=float(90+np.angle(c,deg=True)),scalar_measured_boundary_degrees=cross(np.rad2deg(ph),sv),actual_boundary_lambda=cross(ds,vals),predicted_boundary_lambda=cross(ds,preds),d=ds.tolist(),rho_phase_degrees=phases,dot=vals,predicted_dot=preds,cosine=cosines,fd_error=max(errs),scalar_identity_error=max(relative))
try:
 for s in E.SEEDS:
  for kind in ['complex_linear','real_linear','complex_normalized','real_normalized']:rows.append(calc(s,kind))
  (P/'results/partial.json').write_text(json.dumps(rows));print('V4',s,len(rows),round(time.time()-t,2),flush=True)
 c=1+1j;angles=np.arange(181);dots=np.cos(np.deg2rad(angles))+np.sin(np.deg2rad(angles));check={'c':E.pack(c),'predicted_boundary':135.,'measured_boundary':cross(angles,dots)}
 (P/'results/all_runs.json').write_text(json.dumps(rows,indent=2));(P/'results/strong_correlation.json').write_text(json.dumps(check,indent=2));(P/'results/runtime.json').write_text(json.dumps({'host':platform.node(),'pid':__import__('os').getpid(),'wall_seconds':time.time()-t,'rows':len(rows)}));print('DONE')
except BaseException:
 (P/'results/failure.txt').write_text(traceback.format_exc());raise
