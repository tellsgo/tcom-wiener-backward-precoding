import os,sys,pathlib,json,time,hashlib,platform,traceback
R=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'shared/src'))
import experiment as E
import communication as C
import numpy as np
P=R/'V3';t=time.time()
files=[pathlib.Path(__file__),P/'SPEC.md',R/'shared/src/communication.py',R/'shared/src/experiment.py',R/'shared/configs/communication.json']
(P/'freeze_message.json').write_text(json.dumps({'time':time.time(),'hashes':{str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}},indent=2))
try:
 check=C.verify();(P/'results/message_preflight.json').write_text(json.dumps(check,indent=2));rows=[]
 for d in [.3,.45,.55]:
  gg=E.geo('broad',d);g=C.geo(d);g['d']=d
  assert np.linalg.norm(g['r']-gg['r0'])<1e-10 and np.linalg.norm(g['t']-gg['rt'])<1e-10
  for s in E.SEEDS:
   z0=C.norm(C.cn(C.rng(s,101),(8,2,4)));co,oracle,scalar,ci=C.calibration(g,s)
   for m in ['phase','phase2','phase1','scalar','doppler','csi']:
    phi=np.angle(scalar)
    if m=='phase2':phi=np.round(phi/(np.pi/2))*(np.pi/2)
    if m=='phase1':phi=0 if np.cos(phi)>=0 else np.pi
    post=scalar if m=='scalar' else np.exp(1j*np.deg2rad(gg['info']['doppler_degrees'])) if m=='doppler' else np.exp(1j*phi)
    x=C.train('csi_rf' if m=='csi' else 'scalar_est',g,s,z0,co,oracle,post)
    x.update(method=m,case='broad/'+str(d),geometry=gg['info'],service={'ce':x['final']['ce'],'accuracy':1-x['final']['bler']},calibration=ci,post=E.pack(post));rows.append(x)
  (P/'results/message_partial.json').write_text(json.dumps(rows));print('MESSAGE',d,len(rows),round(time.time()-t,2),flush=True)
 (P/'results/message_runs.json').write_text(json.dumps(rows,indent=2));(P/'results/message_summary.json').write_text(json.dumps(E.summary(rows),indent=2));(P/'results/message_runtime.json').write_text(json.dumps({'host':platform.node(),'pid':os.getpid(),'wall_seconds':time.time()-t,'rows':len(rows)}));print('DONE')
except BaseException:
 (P/'results/message_failure.txt').write_text(traceback.format_exc());raise
