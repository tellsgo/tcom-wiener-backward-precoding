"""Independent saved-model replay; reads both preflight and formal raw data."""
import os,sys
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np
import json,hashlib,time,datetime
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 t=time.time();free=json.loads((R/'freeze.json').read_text());freeze_errors=[p for p,h in free['hashes'].items() if sha(R/p)!=h];source_errors=[]
 for name,entry in json.loads((R/'SOURCE_MAP.json').read_text()).items():
  if sha(Path(entry['source']))!=entry['sha256'] or sha(R/'sources'/name)!=entry['sha256']:source_errors.append(name)
 checks=[];max_ce=0.;max_acc=0.;count=0;norm_errors=[]
 for stage in ['preflight','formal']:
  parent=R/'results'/stage
  if not parent.exists():continue
  for dest in sorted(parent.iterdir()):
   if not (dest/'rows.jsonl').exists():continue
   rows=[json.loads(s) for s in (dest/'rows.jsonl').read_text().splitlines()]
   for seed in sorted(set(r['seed'] for r in rows)):
    with np.load(dest/f'raw_{seed}.npz') as z:tf=z['tf'];ti=z['ti'];tn=z['tn']
    for row in [r for r in rows if r['seed']==seed]:
     W=np.array(row['final_W_real'])+1j*np.array(row['final_W_imag']);w=np.array(row['final_w']);b=row['final_b'];k=row['tone'];inputs=ti[:,k];x=inputs@W.T;y=np.sum(tf[:,k]*x[:,None,:],axis=2)+tn[:,k];logits=b+np.tanh(abs(y)**2)@w;labels=(inputs[:,0]*inputs[:,1]>0).astype(float)
     ce=float(np.mean(np.logaddexp(0,logits)-labels*logits));acc=float(np.mean((logits>=0)==labels));e=abs(ce-row['ce']);a=abs(acc-row['accuracy']);max_ce=max(max_ce,e);max_acc=max(max_acc,a);count+=1
     assert e<1e-11 and a==0,(dest,seed,row['arm'],k,e,a)
     if row['arm']=='lap_stat' and (row['pilot_pairs'] or row['seed_norm_feedback_bits']):norm_errors.append([str(dest),seed])
    checks.append(dict(stage=stage,cell=dest.name,seed=seed,rows=sum(r['seed']==seed for r in rows)))
   print('AUDITED',stage,dest.name,flush=True)
 out=dict(passed=not (freeze_errors or source_errors or norm_errors),freeze_errors=freeze_errors,readonly_source_errors=source_errors,zero_feedback_errors=norm_errors,replayed_rows=count,max_ce_error=max_ce,max_accuracy_error=max_acc,checks=checks,elapsed_s=time.time()-t,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 (R/'AUDIT.json').write_text(json.dumps(out,indent=2));assert out['passed'];print('AUDIT_PASSED',count,max_ce,max_acc,flush=True)
if __name__=='__main__':main()
