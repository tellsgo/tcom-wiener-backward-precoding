"""Independent saved-model evaluation and artifact/protocol audit; no training."""
import os,sys
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import json,hashlib,time,datetime
import numpy as np
R=Path(__file__).resolve().parents[1];C=json.loads((R/'configs/config.json').read_text())

def main():
 start=time.time();checks=[];maxce=maxacc=maxunit=0.;nrows=0;rawfiles=0
 freeze=json.loads((R/'freeze.json').read_text())
 for p,h in freeze['hashes'].items():assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p
 source=json.loads((R/'SOURCE_HASHES.json').read_text());source_after={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in source};assert source==source_after
 (R/'SOURCE_HASHES_AFTER.json').write_text(json.dumps(source_after,indent=2))
 for stage in ['preflight','formal']:
  for cell in C['cells']:
   dest=R/'results'/stage/cell['id']
   if not (dest/'summary.json').exists():continue
   s=json.loads((dest/'summary.json').read_text());seeds=C['preflight_seeds'] if stage=='preflight' else C['seeds'];assert s['seeds']==seeds
   rows=[json.loads(x) for x in (dest/'rows.jsonl').read_text().splitlines()]
   with np.load(dest/'bootstrap.npz') as z:
    ix=z['indices'];assert ix.shape==(20000,len(seeds))
    expected=np.random.default_rng(C['bootstrap_seed']).integers(0,len(seeds),(20000,len(seeds)));assert np.array_equal(ix,expected)
    for a in s['arms']:
     for metric in ['ce','accuracy']:
      v=np.array([np.mean([r[metric] for r in rows if r['seed']==seed and r['arm']==a]) for seed in seeds]);assert np.allclose(v,s['arms'][a][metric]['per_seed'],rtol=0,atol=1e-14)
      assert abs(v.mean()-s['arms'][a][metric]['mean'])<1e-14
      assert np.max(abs(z[a+'_'+metric]-v[ix].mean(1)))<1e-14
    for key,val in s['paired_differences'].items():
     base,metric=key.rsplit('_',1);a,b=base.split('_minus_');v=np.array(s['arms'][a][metric]['per_seed'])-np.array(s['arms'][b][metric]['per_seed']);assert abs(v.mean()-val['mean'])<1e-14
     assert np.allclose(np.quantile(v[ix].mean(1),[.025,.975]),val['ci95'],rtol=0,atol=1e-14)
    if 'procrustes_minus_best_wait' in s:
     v=np.array(s['arms']['procrustes_stat']['ce']['per_seed']);x=np.array(s['arms']['wait']['ce']['per_seed']);y=np.array(s['arms']['wait_phase']['ce']['per_seed']);expected=v[ix].mean(1)-np.minimum(x[ix].mean(1),y[ix].mean(1));assert np.max(abs(expected-z['procrustes_minus_best_wait']))<1e-14
   for seed in seeds:
    sr=[r for r in rows if r['seed']==seed];keys=[(r['arm'],r['tone']) for r in sr];assert len(keys)==len(set(keys))
    for arm in s['arms']:assert sorted(r['tone'] for r in sr if r['arm']==arm)==list(range(cell['tones']))
    with np.load(dest/f'raw_{seed}.npz') as data, np.load(dest/f'matrices_{seed}.npz') as mats:
     rawfiles+=1
     for a in s['arms']:
      m=mats[a];e=float(np.linalg.norm(np.einsum('ij,jk->ik',m.conj().T,m)-np.eye(cell['nr'])));maxunit=max(maxunit,e);assert e<1e-10
     if cell['kind']=='CDL':
      with np.load(dest/f'wait_grid_{seed}.npz') as z:
       grid=z['grid'];rho=z['rho'];geo=json.loads((dest/f'geometry_{seed}.json').read_text());pw=geo['wait_phase'];ixg=int(np.argmax(np.abs(rho[1:])))+1;assert ixg==pw['grid_index'];assert len(grid)==3001 and grid[ixg]>grid[0];assert abs(grid[-1]-grid[0]-3)<1e-12
       assert np.max(abs(mats['wait_phase']-np.exp(1j*pw['phase_rad'])*np.eye(4)))<1e-14
      with np.load(dest/f'geometry_{seed}.npz') as g:
       for key,dval in [('b',geo['details']['d_lambda']),('bneg',geo['wait'].get('d_lambda')),('bphase',pw['d_lambda'])]:
        if key not in data or dval is None:continue
        ph=data['train_phases'][:8];ray=np.exp(1j*ph)*np.exp(2j*np.pi*dval*g['nu']);expected=np.einsum('br,jr->bj',ray,g['kernel']).reshape(8,8,4,2);assert np.max(abs(expected-data[key][:8]))<1e-12
     for row in sr:
      nrows+=1;W=np.array(row['final_W_real'])+1j*np.array(row['final_W_imag']);w=np.array(row['final_w']);b=row['final_b'];arm=row['arm']
      if cell['kind']=='CDL':
       k=row['tone'];inp=data['ti'][:,k];f=data['tf'][:,k];noise=data['tn'][:,k]
      else:inp=data['ti'];f=data['tf'];noise=data['tn']
      x=np.einsum('bi,ni->bn',inp,W);y=np.einsum('bmn,bn->bm',f,x)+noise;z=b+np.einsum('bi,i->b',np.tanh(np.abs(y)**2),w);labels=(inp[:,0]*inp[:,1]>0)
      ce=float(np.mean(np.logaddexp(0,z)-labels*z));acc=float(np.mean((z>=0)==labels));e=abs(ce-row['ce']);ae=abs(acc-row['accuracy']);maxce=max(maxce,e);maxacc=max(maxacc,ae);assert e<1e-12 and ae<1e-12
      assert row['updates']==120 and row['training_samples']==3840;assert row['max_tx_energy']<=1+1e-10 and row['max_reverse_energy']<=1+1e-10
      assert np.linalg.norm(W)<=1/np.sqrt(3)+1e-12
      expected='ideal' if arm=='CSI' else 'fixed_L' if cell['kind']=='B1' or arm in ['lap_stat','procrustes_stat_fixed'] else 'unit_16bit_norm';assert row['normalization']==expected
      assert row['seed_norm_feedback_bits']==(16*3840 if expected=='unit_16bit_norm' else 0)
   checks.append(dict(stage=stage,cell=cell['id'],seeds=len(seeds),rows=len(rows),passed=True))
 result=dict(passed=True,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),elapsed_s=time.time()-start,rows_recomputed=nrows,raw_worlds_checked=rawfiles,max_ce_error=maxce,max_accuracy_error=maxacc,max_unitarity_error=maxunit,freeze_pass=True,readonly_sources_unchanged=True,cells=checks)
 (R/'results/independent_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
