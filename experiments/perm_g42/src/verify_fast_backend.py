import experiment as E
import fast_backend as F
import numpy as np,itertools,time
out=[]
for n in [7,9]:
 g=E.geometry(n,15,.383);d=E.world(E.C['diagnostic_seed'],g);p=np.array(list(itertools.islice(itertools.permutations(range(n)),128)))
 E.np=np;t=time.time();old=E.train(d,E.C['diagnostic_seed'],n,perms=p);to=time.time()-t
 F.install(E);t=time.time();new=E.train(d,E.C['diagnostic_seed'],n,perms=p);tn=time.time()-t
 errs={k:float(np.max(abs(old[k]-new[k]))) for k in ['W','w','b','ce','accuracy']}
 assert max(errs[k] for k in ['W','w','b'])<1e-9 and errs['ce']<1e-11 and errs['accuracy']==0,errs
 out.append(dict(n=n,diagnostic_seed=E.C['diagnostic_seed'],candidate_count=len(p),errors=errs,old_seconds=to,new_seconds=tn,speedup=to/tn,float_dtype='float64',complex_dtype='complex128'))
E.dump(E.R/'results/verification_fast_backend.json',out);print(out)
