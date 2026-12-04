import experiment as E
import numpy as np,time
R=E.R;rg=np.random.default_rng(E.C['diagnostic_seed']);k,b,m=128,256,9
W=E.cn(rg,(k,2,3));inp=rg.choice([-1.,1.],(b,3));x=np.einsum('kni,bi->kbn',W,inp);f=E.cn(rg,(b,m,2));patterns=np.array(list(__import__('itertools').product([-1.,1.],repeat=3)));ix=((inp[:,0]>0)*4+(inp[:,1]>0)*2+(inp[:,2]>0)).astype(int)
def pattern():
 small=W[:,None,:,0]*patterns[None,:,None,0]+W[:,None,:,1]*patterns[None,:,None,1]+W[:,None,:,2]*patterns[None,:,None,2]
 return small[:,ix,:]
checks=[('x_pattern',lambda:np.einsum('kni,bi->kbn',W,inp),pattern),('y_matmul',lambda:np.einsum('bmn,kbn->kbm',f,x),lambda:np.matmul(x.transpose(1,0,2),f.transpose(0,2,1)).transpose(1,0,2))]
out=[]
for name,old,new in checks:
 err=float(np.max(abs(old()-new())));times=[]
 for fun in [old,new]:
  t=time.time()
  for i in range(30):z=fun()
  times.append(time.time()-t)
 out.append(dict(name=name,error=err,old=times[0],new=times[1],speedup=times[0]/times[1]))
E.dump(R/'logs/contract_benchmark2.json',out);print(out)
