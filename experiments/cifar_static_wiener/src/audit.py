import numpy as np,torch
from common import C,R,dump,freeze_check,gen
from channels import make_bank,cdl_geometry,cdl_stats,stats
from train import OTA

def run():
    freeze_check();rows=[]
    for cell in C['cells']:
        p=make_bank(C['preflight_seeds'][0],cell,R/'results/banks')
        with np.load(p) as z:
            hf=z['H'][:,0].astype(complex);hr=z['H'][:,1].astype(complex)
            e00=np.einsum('brt,bst->rs',hf,hf.conj())/(len(hf)*4)
            e10=np.einsum('brt,bst->rs',hr,hf.conj())/(len(hf)*4)
            er0=float(np.linalg.norm(e00-z['C00'])/np.linalg.norm(z['C00']));er1=float(np.linalg.norm(e10-z['C10'])/np.linalg.norm(z['C00']))
            joint=np.block([[z['C00'],z['C10'].conj().T],[z['C10'],z['C00']]])
            mine=float(np.linalg.eigvalsh(joint).min());assert mine>-1e-9
            objective=float(np.trace(z['C10'].conj().T@z['unitary']).real);expected=float(np.linalg.svd(z['C10'],compute_uv=False).sum())
            assert abs(objective-expected)<1e-10;assert max(er0,er1)<.15,(cell,er0,er1)
            rows.append(dict(cell=cell,empirical_C00_relative_error=er0,empirical_C10_error_over_C00=er1,joint_min_eigenvalue=mine,polar_objective_error=abs(objective-expected)))
    torch.manual_seed(4)
    s=torch.randn(3,8,4,dtype=torch.complex128,requires_grad=True);hf=torch.randn(4,4,dtype=torch.complex128);hr=torch.randn(4,4,dtype=torch.complex128)
    q,_=torch.linalg.qr(torch.randn(4,4,dtype=torch.complex128));gy=torch.randn(3,8,4,dtype=torch.complex128);nb=torch.zeros_like(s)
    for ideal in [False,True]:
        y=OTA.apply(s,hf,hr,nb,q,ideal);actual=torch.autograd.grad(y,s,gy)[0]
        expected=gy@hf.conj() if ideal else gy@q.T@hr.conj()
        assert torch.max(abs(actual-expected))<1e-10
    dump(R/'results/audit.json',dict(passed=True,channel_checks=rows,ota_ideal_and_corrected_checked=True))
if __name__=='__main__':run()
