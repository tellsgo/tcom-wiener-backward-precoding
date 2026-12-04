import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import pathlib,json,hashlib,csv,re
import numpy as np
R=pathlib.Path(__file__).resolve().parents[1]; I=R.parents[2]/'input/branches/statistical_adjoint/geometry_v1'
files=[R/'SPEC.md',pathlib.Path(__file__)]
(R/'freeze_manifest.json').write_text(json.dumps({str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
text=(I/'results/REPORT.md').read_text().split('## All directional outcomes')[1].split('## Variance')[0]; out=[]
th=2*np.pi*np.arange(128)/128;x=np.array([0,.5,1.]);mu=np.deg2rad(35)
for line in text.splitlines():
 if not re.match(r'\| (isotropic|broad_asymmetric)/',line):continue
 cells=[s.strip() for s in line.split('|')[1:-1]]
 if len(cells)!=6:continue
 spectrum,direction,dd=cells[0].split('/');d=float(dd)
 p=np.ones(128) if spectrum=='isotropic' else .7*np.exp(2*np.cos(th-mu))/np.i0(2)+.3;p/=p.sum()
 motion=0 if direction=='parallel' else np.pi/2
 a0=np.exp(2j*np.pi*np.outer(x,np.cos(th)));a1=a0*np.exp(2j*np.pi*d*np.cos(th-motion))
 c0=(a0*p)@a0.conj().T;c1=(a1*p)@a0.conj().T
 rho=np.trace(c1)/np.trace(c0)
 s0=a0.conj()*np.sqrt(p);st=s0*np.exp(2j*np.pi*d*np.cos(th-motion))
 r0=s0@s0.conj().T;rt=st@s0.conj().T
 rho_code=np.trace(rt)/np.trace(r0)
 pred=float(np.cos(np.angle(rho)));actual=float(cells[2]);err=abs(pred-actual)
 out.append(dict(case=cells[0],rho_real=float(rho.real),rho_imag=float(rho.imag),magnitude=float(abs(rho)),phase_degrees=float(np.angle(rho,deg=True)),predicted_cosine=pred,reported_raw_cosine=actual,abs_error=err,rho_definition_error=float(abs(rho-rho_code)),full_C00_difference=float(np.linalg.norm(c0-r0)),full_C10_difference=float(np.linalg.norm(c1-rt)),scalar_operator_miss=float(np.linalg.norm(rt-rho*r0)/max(np.linalg.norm(rt),1e-30))))
assert len(out)==16
with (R/'results/comparison.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
summary={'cases':out,'over_005':sum(r['abs_error']>.05 for r in out),'max_error':max(r['abs_error'] for r in out),'mean_absolute_error':float(np.mean([r['abs_error'] for r in out])),'wrong_signs':sum(r['predicted_cosine']*r['reported_raw_cosine']<0 for r in out)}
summary['training_gate_pass']=summary['over_005']<9
(R/'results/results.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
