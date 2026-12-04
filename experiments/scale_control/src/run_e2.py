"""Run jobs 'seed arm lr norm' (one per line), worker K of N on GPU G. Skips jobs whose result json exists.
Usage: python src/run_e2.py JOBFILE K N GPU"""
import os,sys,subprocess,json,time
from common import R
jobs=[l.split() for l in open(sys.argv[1]) if l.strip()]
k,n,gpu=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu);(R/'logs').mkdir(exist_ok=True)
for i,(s,arm,lr,norm) in enumerate(jobs):
    if i%n!=k: continue
    tag=f'MOB_{s}_{arm}_lr{float(lr):g}_{norm}'
    if (R/'results'/'e2'/f'{tag}.json').exists(): continue
    t0=time.time()
    with open(R/'logs'/f'{tag}.log','w') as f:
        rc=subprocess.call([sys.executable,str(R/'src'/'train_e2.py'),'--stage','e2','--bank_prefix','MOB2','--cell','MOB','--seed',s,'--arm',arm,'--lr',lr,'--norm',norm],stdout=f,stderr=subprocess.STDOUT,env=env,cwd=str(R))
    with open(R/'logs'/'events.jsonl','a') as f: f.write(json.dumps(dict(tag=tag,worker=k,gpu=gpu,rc=rc,wall_s=time.time()-t0,host=os.uname().nodename,t=time.time()))+'\n')
