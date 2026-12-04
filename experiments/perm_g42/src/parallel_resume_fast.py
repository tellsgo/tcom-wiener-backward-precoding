"""Execution-only checkpoint continuation; frozen numerical kernels are unchanged."""
import experiment as E
import fast_backend
fast_backend.install(E)
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np,json,os,time,hashlib,traceback,signal
from scipy.stats import spearmanr,rankdata
R=E.R;C=E.C

def seed_work(args):
 n,angle,d,seed=args;tag=f'n{n}_a{angle}';dest=R/'results'/tag;ex=dest/'exhaustive';g=E.geometry(n,angle,d);p=np.load(dest/'assignments.npz')['perms'];N=len(p);started=time.time()
 path=ex/f'seed_{seed}.npz'
 if path.exists():
  z=np.load(path);assert z['accuracy'].shape==(N,);return dict(seed=seed,reused_seed=True,seconds=0.)
 data=E.world(seed,g)
 if not (dest/f'world_{seed}.npz').exists():np.savez_compressed(dest/f'world_{seed}.npz',**data)
 arr=np.empty(N);ce=np.empty(N);W=np.empty((N,2,3),complex);w=np.empty((N,n));b=np.empty(N);done=0;fresh=0
 for start in range(0,N,C['permutation_chunk']):
  end=min(start+C['permutation_chunk'],N);file=ex/f's{seed}_chunk{start:06d}.npz'
  if file.exists():
   try:
    z=np.load(file);assert int(z['start'])==start and int(z['end'])==end
    for k in ['W','w','b','accuracy','ce']:assert np.isfinite(z[k]).all()
    o={k:z[k] for k in ['W','w','b','accuracy','ce']};done+=1
   except Exception:
    # Interrupted archive is preserved, never silently discarded.
    file.rename(file.with_suffix('.npz.interrupted'));E.dump(ex/f's{seed}_chunk{start:06d}_recovery.json',dict(reason=traceback.format_exc(),action='preserve interrupted archive then exact recomputation'));o=None
  else:o=None
  if o is None:
   o=E.train(data,seed,n,perms=p[start:end]);tmp=file.with_suffix('.partial.npz');np.savez_compressed(tmp,start=start,end=end,**{k:o[k] for k in ['W','w','b','accuracy','ce','max_forward_power','max_reverse_power']});os.replace(tmp,file);fresh+=1
  arr[start:end]=o['accuracy'];ce[start:end]=o['ce'];W[start:end]=o['W'];w[start:end]=o['w'];b[start:end]=o['b']
  if (start//C['permutation_chunk'])%100==0 or end==N:
   E.dump(R/f'logs/progress_{tag}_{seed}.json',dict(cell=tag,seed=seed,completed=end,total=N,seconds=time.time()-started,pid=os.getpid(),reused_chunks=done,new_chunks=fresh))
 np.savez_compressed(path,accuracy=arr,ce=ce,W=W,w=w,b=b)
 return dict(seed=seed,reused_seed=False,reused_chunks=done,new_chunks=fresh,seconds=time.time()-started)

def main():
 E.check_freeze('freeze_formal.json');E.check_freeze('freeze_orchestration.json');E.check_freeze('freeze_acceleration.json')
 gate=json.loads((R/'results/precheck.json').read_text());assert gate['passed'];d=gate['selected_d'];primary=json.loads((R/'results/primary.json').read_text());cofile=R/'results/correlations.json';correlations=json.loads(cofile.read_text()) if cofile.exists() else [];events=json.loads((R/'results/stop_events.json').read_text());closed={x['line'] for x in events if x['action']=='falsified_stop'}
 raw=[json.loads(s) for s in (R/'results/formal_raw.jsonl').read_text().splitlines()];runtime=[]
 for n in [7,9]:
  for angle in [15,37,73]:
   if len(closed)==3:break
   tag=f'n{n}_a{angle}';dest=R/'results'/tag
   pm=next((p for p in primary if p['n']==n and p['angle']==angle),None);co=next((p for p in correlations if p['n']==n and p['angle']==angle),None)
   if co and (pm or {'G42.1','G42.2'}.issubset(closed)):continue
   dest.mkdir(exist_ok=True);g=E.geometry(n,angle,d)
   if (dest/'assignments.npz').exists():
    asn=np.load(dest/'assignments.npz');perms=asn['perms'];scores=asn['scores'];ids={k:int(asn[k]) if k!='optimum' else float(asn[k]) for k in ['LAP','heuristic','S0','optimum']}
   else:
    perms,scores,ids=E.assignments(g);np.savez_compressed(dest/'geometry.npz',**g);np.savez_compressed(dest/'assignments.npz',perms=perms,scores=scores,**ids)
    E.dump(dest/'selection.json',dict(**ids,permutation_LAP=perms[ids['LAP']].tolist(),permutation_heuristic=perms[ids['heuristic']].tolist(),rho_LAP=float(scores[ids['LAP']]/n),rho_S0=float(scores[ids['S0']]/n),rho_heuristic=float(scores[ids['heuristic']]/n)))
   if pm is None and not {'G42.1','G42.2'}.issubset(closed):
    rows=[r for r in raw if r['n']==n and r['angle']==angle]
    for seed in C['seeds']:
     existing=[r for r in rows if r['seed']==seed];assert len(existing) in [0,5],('partial main rows require explicit recovery',tag,seed)
     if existing:continue
     data=E.world(seed,g);np.savez_compressed(dest/f'world_{seed}.npz',**data);m,cal=E.polar(data);np.savez_compressed(dest/f'polar_{seed}.npz',**cal)
     mats=np.stack([np.eye(n),E.matrix(perms[ids['LAP']]),E.matrix(perms[ids['heuristic']]),m]);o=E.train(data,seed,n,mats=mats)
     np.savez_compressed(dest/f'main_models_{seed}.npz',**{k:o[k] for k in ['W','w','b','ce','accuracy']},mats=mats);E.dump(dest/f'main_trace_{seed}.json',o['trace'])
     for i,method in enumerate(['S0','S_LAP','S_heuristic','polar_64']):
      r=E.rowout(o,i,seed,n,angle,d,method);rows.append(r);E.append(R/'results/formal_raw.jsonl',r)
     o=E.train(data,seed,n,csi=True);np.savez_compressed(dest/f'csi_model_{seed}.npz',**{k:o[k] for k in ['W','w','b','ce','accuracy']});r=E.rowout(o,0,seed,n,angle,d,'CSI');rows.append(r);E.append(R/'results/formal_raw.jsonl',r)
    pm=E.endpoints(rows);pm.update(n=n,angle=angle);primary.append(pm);E.dump(R/'results/primary.json',primary)
    for line,key in [('G42.1','G421_falsified'),('G42.2','G422_falsified')]:
     if line not in closed and pm[key]:closed.add(line);events.append(dict(line=line,cell=tag,action='falsified_stop',endpoint=pm))
    E.dump(R/'results/stop_events.json',events);print('MAIN '+json.dumps(pm),flush=True)
   if co is None and 'G42.3' not in closed:
    ex=dest/'exhaustive';ex.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn')) as pool:
     futures=[pool.submit(seed_work,(n,angle,d,seed)) for seed in C['seeds']]
     for fut in as_completed(futures):
      result=fut.result();result['cell']=tag;runtime.append(result);E.dump(R/'logs/accelerated_completed_seeds.json',runtime);print('SEED '+json.dumps(result),flush=True)
    arr=np.stack([np.load(ex/f'seed_{s}.npz')['accuracy'] for s in C['seeds']]);cea=np.stack([np.load(ex/f'seed_{s}.npz')['ce'] for s in C['seeds']]);mean=arr.mean(0);rho=float(spearmanr(np.round(scores,12),mean).statistic);sr=[float(spearmanr(np.round(scores,12),a).statistic) for a in arr]
    # Same descriptive bootstrap kernel; no changes to the estimator or gate.
    boot=[];rr=np.random.default_rng(C['bootstrap_seed']);rank=rankdata(np.round(scores,12));rank-=rank.mean();norm=np.linalg.norm(rank)
    for _ in range(256):
     v=rankdata(np.mean(arr[rr.integers(0,8,8)],axis=0));v-=v.mean();boot.append(float(np.dot(rank,v)/(norm*np.linalg.norm(v))))
    co=dict(n=n,angle=angle,candidate_count=len(perms),seed_count=8,spearman=rho,per_seed_rhos=sr,descriptive_seed_bootstrap_ci95=np.quantile(boot,[.025,.975]).tolist(),falsified=rho<.70,supported=rho>=.85)
    np.savez_compressed(ex/'aggregate.npz',mean_accuracy=mean,mean_ce=cea.mean(0),accuracy_by_seed=arr,scores=scores);E.dump(ex/'correlation.json',co);correlations.append(co);E.dump(cofile,correlations);print('CORRELATION '+json.dumps(co),flush=True)
    if co['falsified']:closed.add('G42.3');events.append(dict(line='G42.3',cell=tag,action='falsified_stop',endpoint=co));E.dump(R/'results/stop_events.json',events)
 E.dump(R/'results/completion.json',dict(closed=sorted(closed),completed_main_cells=[(p['n'],p['angle']) for p in primary],completed_correlation_cells=[(p['n'],p['angle']) for p in correlations],finished=True))
if __name__=='__main__':
 start=time.time()
 try:main();E.dump(R/'logs/accelerated_runtime.json',dict(seconds=time.time()-start,success=True))
 except BaseException:E.dump(R/'logs/accelerated_failure.json',dict(traceback=traceback.format_exc(),seconds=time.time()-start));raise
