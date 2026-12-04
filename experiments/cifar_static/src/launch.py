"""Durable coordinator, four paired workers; preserves failed/partial runs."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import json,time,subprocess,sys,signal,datetime,traceback,platform,hashlib
from common import C,R,dump,freeze_check
from channels import make_bank
from report import render,summarize
from audit import run as audit
DEADLINE=datetime.datetime.fromisoformat(C['deadline_utc']).timestamp()
running={};events=[];closed=set()
def event(**kw):
    events.append(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw));dump(R/'results/events.json',events);print(json.dumps(events[-1]),flush=True)
def terminate_ours():
    for p,lf,job in list(running.values()):
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGTERM)
    for p,lf,job in list(running.values()):
        try:p.wait(timeout=15)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
        lf.close()
    running.clear()
def gpu_inventory():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader'],text=True)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'],text=True)
    busy={line.split(',')[0].strip() for line in apps.splitlines() if line.strip()}
    free=[int(line.split(',')[0]) for line in raw.splitlines() if line.split(',')[1].strip() not in busy]
    return free,raw,apps

def batch(stage,jobs,csi_gate=False):
    global running
    queue=list(jobs);complete=[]
    while queue or running:
        if time.time()>=DEADLINE:event(action='deadline_stop',stage=stage);terminate_ours();return False
        for sl,gpu in enumerate(slots):
            if sl in running or not queue:continue
            # Do not schedule on a GPU acquired by another compute job since launch.
            _,raw,apps=gpu_inventory();uuid=[line.split(',')[1].strip() for line in raw.splitlines() if int(line.split(',')[0])==gpu][0]
            ourpids={p.pid for p,_,_ in running.values()}
            outsider=any(line.split(',')[0].strip()==uuid and int(line.split(',')[1]) not in ourpids for line in apps.splitlines() if line.strip())
            if outsider:continue
            cell,seed,arm=queue.pop(0);make_bank(seed,cell,R/'results/banks')
            tag=f'{cell}_{seed}_{arm}';lf=(R/'logs'/f'{stage}_{tag}.log').open('a')
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(R/'tmp'),XDG_CACHE_HOME=str(R/'cache'),TORCH_HOME=str(R/'cache/torch'),CUDA_CACHE_PATH=str(R/'cache/cuda'))
            p=subprocess.Popen([sys.executable,str(R/'src/train.py'),'--stage',stage,'--cell',cell,'--seed',str(seed),'--arm',arm],stdout=lf,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            running[sl]=(p,lf,(cell,seed,arm));event(action='start',stage=stage,cell=cell,seed=seed,arm=arm,gpu=gpu,pid=p.pid)
        for sl,(p,lf,job) in list(running.items()):
            rc=p.poll()
            if rc is None:continue
            lf.close();del running[sl];cell,seed,arm=job;path=R/'results'/stage/f'{cell}_{seed}_{arm}.json'
            event(action='finish',stage=stage,cell=cell,seed=seed,arm=arm,rc=rc)
            if rc!=0 or not path.exists():
                dump(R/'results/preflight_gate.json',dict(passed=False,reason='runtime_failure',stage=stage,job=job,returncode=rc));terminate_ours();return False
            row=json.loads(path.read_text());complete.append(row)
            if csi_gate and row['final_acc']<.85:
                dump(R/'results/preflight_gate.json',dict(passed=False,reason='CSI_final_accuracy_below_85_percent',failed_job=job,final_acc=row['final_acc'],source=str(path.relative_to(R)),completed_CSI=[dict(cell=r['cell'],seed=r['seed'],final_acc=r['final_acc']) for r in complete]))
                event(action='preflight_stop_below_threshold',cell=cell,seed=seed,final_acc=row['final_acc']);terminate_ours();return False
        time.sleep(2)
    return True

def main():
    global slots
    freeze_check();free,raw,apps=gpu_inventory();dump(R/'logs/gpu_before.json',dict(gpus=raw,compute_apps=apps,free=free))
    if not free:raise RuntimeError('No idle GPU; no other processes were stopped')
    slots=free+free
    import torch,numpy,scipy
    dump(R/'logs/environment.json',dict(host=platform.node(),pid=os.getpid(),python=sys.executable,python_version=sys.version,torch=torch.__version__,numpy=numpy.__version__,scipy=scipy.__version__,slots=slots,start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),deadline_utc=C['deadline_utc']))
    audit();event(action='audit_passed')
    jobs=[(cell,s,'CSI') for cell in C['cells'] for s in C['preflight_seeds']]
    if not batch('preflight',jobs,True):return
    if not batch('preflight',[(cell,s,a) for cell in C['cells'] for s in C['preflight_seeds'] for a in C['arms'] if a!='CSI']):return
    dump(R/'results/preflight_gate.json',dict(passed=True,reason='All six CSI >=85%; all 30 preflight runs complete',seeds=C['preflight_seeds']))
    for cell in C['cells']:
        if not batch('formal',[(cell,s,a) for s in C['seeds'] for a in C['arms']]):return
        res=summarize()
        for line,d in res['decisions'].items():
            if d['verdict']=='触发证伪线' and line not in closed:
                closed.add(line);event(action='line_closed_falsified',line=line,decision=d)
    event(action='all_formal_complete')

if __name__=='__main__':
    for p in ['logs','results','tmp','cache']: (R/p).mkdir(exist_ok=True)
    status='completed';start=time.time()
    try:main()
    except BaseException as e:
        status='error';(R/'logs'/f'failure_{time.time_ns()}.txt').write_text(traceback.format_exc());event(action='failure',error=repr(e));raise
    finally:
        terminate_ours();render();free,raw,apps=gpu_inventory()
        dump(R/'logs/exit.json',dict(status=status,elapsed_s=time.time()-start,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),gpu_snapshot=raw,compute_apps=apps,own_children_remaining=0))
