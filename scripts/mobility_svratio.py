# Usage: python3 mobility_svratio.py $WORK/2026-11-20/pbp-tcom-cifar-mobility-ext16/src . Percentiles of sigma_min/sigma_max of A over CDL segments and mean Q^2, used in v29 Sec. V-B1.
"""Main term m(M) vs normalized alignment c(M)=Re tr(C10^H M)/sqrt(trC00 * tr(M^H C00 M)),
which is the relevant figure when the backward signal is renormalized (only the direction counts).
Optimum of c over all M: M_w ∝ C00^{-1} C10, value sqrt(tr(C10^H C00^{-1} C10)/trC00)."""
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1])
from scipy.special import j0
from common import C
from mobility import trajectory
from channels import cdl_geometry, tdl_cov
def mt(c00,c10,M):
    return float(np.real(np.trace(c10.conj().T@M))/np.trace(c00).real)
def cs(c00,c10,M):
    e=np.real(np.trace(M.conj().T@c00@M)); return 0. if e<=0 else float(np.real(np.trace(c10.conj().T@M))/np.sqrt(np.trace(c00).real*e))
lam=C['light_speed_mps']/C['carrier_hz']; n=C['epochs']*(50000//C['batch']); nf=(n+99)//100
acc={}; ratios=[]; q2=[]
res={k:{'m':[],'c':[]} for k in ['none','phase','unitary','mf','mfc','zf','wien']}
for seed in C['seeds']:
    v,th,env=trajectory(seed,nf); geo={p:cdl_geometry(seed,p) for p in 'ABC'}; ctdl=tdl_cov()
    for b in range(nf):
        d=v[b]/3.6*C['tau_s']/lam
        if env[b]=='TDL': c00=ctdl; c10=j0(2*np.pi*d)*c00
        else:
            g=geo[env[b]]; nu=g['nu_x']*np.cos(th[b])+g['nu_y']*np.sin(th[b])
            c00=(g['ar']*g['pr'])@g['ar'].conj().T; c10=(g['ar']*(g['pr']*np.exp(2j*np.pi*d*nu)))@g['ar'].conj().T
        u,sv,vh=np.linalg.svd(c10); A=c10@np.linalg.inv(c00); sa=np.linalg.svd(A,compute_uv=False); (ratios.append(sa[-1]/sa[0]) if env[b]!="TDL" else None); q2.append(float(np.real(np.trace(c10.conj().T@np.linalg.solve(c00,c10)))/np.trace(c00).real))
        Ms=dict(none=np.eye(4), phase=np.exp(1j*np.angle(np.trace(c10)))*np.eye(4), unitary=u@vh,
                mf=A/np.linalg.norm(A,2), mfc=c10/np.linalg.norm(c10,2),
                zf=(lambda z: z/np.linalg.norm(z,2))(np.linalg.pinv(A.conj().T,rcond=1e-6)),
                wien=(lambda w: w/np.linalg.norm(w,2))(np.linalg.solve(c00,c10)))
        for k,M in Ms.items(): res[k]['m'].append(mt(c00,c10,M)); res[k]['c'].append(cs(c00,c10,M))
print("sv ratio pct", np.percentile(ratios,[5,25,50,75,95]).round(3), "Q2 mean", round(float(np.mean(q2)),3))
