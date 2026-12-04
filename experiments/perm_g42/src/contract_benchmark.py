import experiment as E
import numpy as np,time,json
R=E.R;rg=np.random.default_rng(E.C['diagnostic_seed']);k,b,m=128,256,9
W=E.cn(rg,(k,2,3));inp=rg.choice([-1.,1.],(b,3));x=np.einsum('kni,bi->kbn',W,inp);f=E.cn(rg,(b,m,2));delta=E.cn(rg,(k,32,m));bp=E.cn(rg,(k,32,m,2));u=rg.normal(size=(k,b,m));w=rg.normal(size=(k,m))
checks=[('x',lambda:np.einsum('kni,bi->kbn',W,inp),lambda:W[:,None,:,0]*inp[None,:,None,0]+W[:,None,:,1]*inp[None,:,None,1]+W[:,None,:,2]*inp[None,:,None,2]),('y',lambda:np.einsum('bmn,kbn->kbm',f,x),lambda:f[None,:,:,0]*x[:,:,None,0]+f[None,:,:,1]*x[:,:,None,1]),('reverse',lambda:np.einsum('kbmn,kbm->kbn',bp,delta),lambda:np.sum(bp*delta[:,:,:,None],axis=2)),('z',lambda:np.einsum('kbm,km->kb',u,w),lambda:np.sum(u*w[:,None,:],axis=2))]
out=[]
for name,old,new in checks:
 err=float(np.max(abs(old()-new())));times=[]
 for fun in [old,new]:
  t=time.time()
  for i in range(30):z=fun()
  times.append(time.time()-t)
 out.append(dict(name=name,error=err,old=times[0],new=times[1],speedup=times[0]/times[1]))
E.dump(R/'logs/contract_benchmark.json',out);print(out)
