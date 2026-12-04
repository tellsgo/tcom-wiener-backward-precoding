"""Run formal CIFAR jobs for the configured cells, split across workers.
Usage: python src/run_jobs.py banks            # build all channel banks (CPU)
       python src/run_jobs.py work K N GPU     # worker K of N on CUDA device GPU
Skips jobs whose results/formal/<tag>.json exists. Writes logs/<tag>.log."""
import os,sys,subprocess,json,time
from common import C,R,dump
from mobility import make_bank_mob as _mb, ARMS
def make_bank(s,c,dest): return _mb(s,dest)
jobs=[(c,s,a) for a in C['arms'] for s in C['seeds'] for c in C['cells']]  # arm-major: key arms first
if sys.argv[1]=='banks':
    for c in C['cells']:
        for s in C['seeds']: print(make_bank(s,c,R/'results'/'banks'),flush=True)
    sys.exit(0)
k,n,gpu=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu)
(R/'logs').mkdir(exist_ok=True)
for i,(c,s,a) in enumerate(jobs):
    if i%n!=k: continue
    tag=f'{c}_{s}_{a}'
    if (R/'results'/'formal'/f'{tag}.json').exists(): continue
    t0=time.time()
    with open(R/'logs'/f'{tag}.log','w') as f:
        rc=subprocess.call([sys.executable,str(R/'src'/'train.py'),'--stage','formal','--cell',c,'--seed',str(s),'--arm',a],stdout=f,stderr=subprocess.STDOUT,env=env,cwd=str(R))
    with open(R/'logs'/'events.jsonl','a') as f: f.write(json.dumps(dict(tag=tag,worker=k,gpu=gpu,rc=rc,wall_s=time.time()-t0,host=os.uname().nodename,t=time.time()))+'\n')
