import experiment as E
import numpy as np,json,hashlib
from pathlib import Path
R=E.R

def scalar(data,seed,n,m):
 W,w,b=E.initial(seed,n,1);W=W[0];w=w[0];b=b[0]
 mw=np.zeros_like(W);vw=np.zeros(W.shape);mr=np.zeros(n+1);vr=mr.copy()
 for step,start in enumerate(range(0,3840,32),1):
  sl=slice(start,start+32);inp=data['inp'][sl];f=data['f'][sl]
  x=np.sum(W[None,:,:]*inp[:,None,:],axis=2);y=np.sum(f*x[:,None,:],axis=2)+data['nf'][sl];u=np.tanh(abs(y)**2);z=b+np.sum(u*w,axis=1);err=1/(1+np.exp(-z))-data['lab'][sl]
  delta=2*err[:,None]*w*(1-u*u)*y
  sd=np.sum(m[None,:,:]*delta[:,None,:],axis=2);gx=np.sum(data['b'][sl].conj()*sd[:,:,None],axis=1)+8*np.sqrt(n)*data['nb'][sl]
  grad=np.mean(gx[:,:,None]*inp[:,None,:],axis=0);gw=np.mean(err[:,None]*u,axis=0)+.001*w;gb=err.mean()
  mw=.9*mw+.1*grad;vw=.99*vw+.01*abs(grad)**2;W-=.025*(mw/(1-.9**step))/(np.sqrt(vw/(1-.99**step))+1e-8);W*=min(1.,1/np.sqrt(3)/np.linalg.norm(W))
  gr=np.r_[gw,gb];mr=.9*mr+.1*gr;vr=.99*vr+.01*gr*gr;pars=np.clip(np.r_[w,b]-.06*(mr/(1-.9**step))/(np.sqrt(vr/(1-.99**step))+1e-8),-4,4);w=pars[:n];b=pars[n]
 return W,w,b

def initial_checks():
 out={}
 for n in [7,9]:
  g=E.geometry(n,15,.383);data=E.world(E.C['diagnostic_seed'],g);W,w,b=E.initial(E.C['diagnostic_seed'],n,1);W=W[0];w=w[0];b=b[0];ix=slice(0,29);inp=data['inp'][ix];f=data['f'][ix]
  def obj(W,w,b):
   y=np.einsum('bmn,ni,bi->bm',f,W,inp)+data['nf'][ix];z=b+np.sum(np.tanh(abs(y)**2)*w,axis=1);return np.mean(np.logaddexp(0,z)-data['lab'][ix]*z)+.0005*np.sum(w*w)
  y=np.einsum('bmn,ni,bi->bm',f,W,inp)+data['nf'][ix];u=np.tanh(abs(y)**2);z=b+np.sum(u*w,axis=1);er=1/(1+np.exp(-z))-data['lab'][ix];delta=2*er[:,None]*w*(1-u*u)*y
  grad=np.einsum('bmn,bm,bi->ni',f.conj(),delta,inp)/29;gw=np.mean(er[:,None]*u,axis=0)+.001*w;gb=er.mean();eps=1e-6;errors=[]
  for i in np.ndindex(W.shape):
   for c in [1,1j]:
    dd=np.zeros_like(W);dd[i]=c;errors.append(abs((obj(W+eps*dd,w,b)-obj(W-eps*dd,w,b))/(2*eps)-np.vdot(grad,dd).real))
  for i in range(n):
   dd=np.zeros(n);dd[i]=1;errors.append(abs((obj(W,w+eps*dd,b)-obj(W,w-eps*dd,b))/(2*eps)-gw[i]))
  errors.append(abs((obj(W,w,b+eps)-obj(W,w,b-eps))/(2*eps)-gb));assert max(errors)<1e-7
  pp=np.stack([np.arange(n),np.arange(n)[::-1],np.roll(np.arange(n),1)]);mats=np.stack([E.matrix(p) for p in pp]);oo=E.train(data,E.C['diagnostic_seed'],n,perms=pp);om=E.train(data,E.C['diagnostic_seed'],n,mats=mats)
  scalar_err=[]
  for j,m in enumerate(mats):
   a,ww,bb=scalar(data,E.C['diagnostic_seed'],n,m);scalar_err.extend([np.max(abs(a-oo['W'][j])),np.max(abs(ww-oo['w'][j])),abs(bb-oo['b'][j])])
  vector_err=max(float(np.max(abs(oo[k]-om[k]))) for k in ['W','w','b','ce','accuracy']);assert max(scalar_err)<1e-9 and vector_err<1e-9
  u,s,vh=np.linalg.svd(g['a']);m=E.mm(u,vh);h=E.mm(g['a'].conj().T,m);assert np.linalg.norm(h-h.conj().T)<1e-10 and np.linalg.eigvalsh(h).min()>-1e-10
  traces=[]
  for p in pp:
   P=E.matrix(p);trace=np.trace(E.mm(E.mm(g['cov'],g['a'].conj().T),P)).real;index=np.sum(g['cross'][p,np.arange(n)].real);traces.append(abs(trace-index))
  assert max(traces)<1e-10
  out[str(n)]=dict(gradient_max_abs=max(errors),scalar_vs_vector_max=float(max(scalar_err)),permutation_vs_matrix_max=vector_err,trace_index_max=float(max(traces)),bessel_error=g['bessel_error'],factor_error=g['factor_error'])
 E.dump(R/'results/verification_initial.json',out);print(json.dumps(out))

if __name__=='__main__':initial_checks()
