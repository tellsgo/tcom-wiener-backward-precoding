"""Run an explicit list of formal tags (one per line in a file), worker K of N on GPU G.
Usage: python src/run_subset.py TAGFILE K N GPU. Skips tags whose results/formal/<tag>.json exists."""
import os,sys,subprocess,json,time
from common import R
tags=[l.strip() for l in open(sys.argv[1]) if l.strip()]
k,n,gpu=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu)
(R/'logs').mkdir(exist_ok=True)
for i,tag in enumerate(tags):
    if i%n!=k: continue
    if (R/'results'/'formal'/f'{tag}.json').exists(): continue
    c,s,a=tag.split('_',2)
    t0=time.time()
    with open(R/'logs'/f'{tag}.log','w') as f:
        rc=subprocess.call([sys.executable,str(R/'src'/'train.py'),'--stage','formal','--cell',c,'--seed',s,'--arm',a],stdout=f,stderr=subprocess.STDOUT,env=env,cwd=str(R))
    with open(R/'logs'/'events.jsonl','a') as f: f.write(json.dumps(dict(tag=tag,worker=k,gpu=gpu,rc=rc,wall_s=time.time()-t0,host=os.uname().nodename,t=time.time()))+'\n')
