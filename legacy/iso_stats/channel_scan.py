"""Channel-only audit, deterministic CPU; no training and no historical code imports."""
from pathlib import Path
import os
R=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(R/'.mplconfig')
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy.optimize import brentq
from scipy.special import j0
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv, json, time
start=time.perf_counter()
N=3; spacing=.5; d=.383; center=35.; gamma=.15

def channel(gap,width=0.,quad=128):
    centers=np.deg2rad([center,center+gap])
    if width==0:
        theta=centers; w=np.ones(2)/2
    else:
        x,v=np.polynomial.legendre.leggauss(quad)
        theta=(centers[:,None]+np.deg2rad(width)*x).ravel();w=np.tile(v/4,2)
    a=np.exp(2j*np.pi*spacing*np.arange(N)[:,None]*np.cos(theta))
    ph=np.exp(2j*np.pi*d*np.cos(theta))
    S=(a*w)@a.conj().T; C=(a*(w*ph))@a.conj().T
    return S,C

def quantities(gap,width=0.,quad=128):
    S,C=channel(gap,width,quad)
    U,s,Vh=np.linalg.svd(C); M=U@Vh; wrong=Vh.conj().T@U.conj().T
    trace=float(np.trace(S).real); scalar=abs(np.trace(C))/trace; polar=sum(s)/trace
    t=np.pi*d*abs(np.cos(np.deg2rad(center))-np.cos(np.deg2rad(center+gap)))
    u=np.exp(2j*np.pi*spacing*np.arange(N)*np.cos(np.deg2rad(center)))/np.sqrt(N)
    v=np.exp(2j*np.pi*spacing*np.arange(N)*np.cos(np.deg2rad(center+gap)))/np.sqrt(N)
    q=min(1.,abs(np.vdot(u,v)))
    exact=np.sqrt(max(0.,1-q*q*np.sin(t)**2))
    lb=.5*(1-q)*abs(np.sin(t))
    return dict(gap_deg=float(gap),halfwidth_deg=width,delta_space=float(polar-scalar),polar=float(polar),scalar=float(scalar),draft_lower_bound=float(lb),exact_point_polar=float(exact),q=float(q),halfphase=float(t),rank_C00=int(np.linalg.matrix_rank(S,tol=1e-10)),lambda_min_C00=float(np.linalg.eigvalsh(S)[0]),correct_objective=float(np.trace(C.conj().T@M).real/trace),draft_objective=float(np.trace(C.conj().T@wrong).real/trace))

# Primary scan and independent SVD versus rank-two closed form check.
angles=np.linspace(0,40,801)
rows=[quantities(x) for x in angles]
with (R/'channel_scan.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
# Stated, fixed sensitivity cases; half-width is NOT supplied by the draft.
sens=[quantities(x,width,64) for width in (1.,5.) for x in np.linspace(0,40,161)]
with (R/'finite_width_scan.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=sens[0]);w.writeheader();w.writerows(sens)
critical=brentq(lambda x: quantities(x)['delta_space']-gamma,0,40)
# Draft critical-angle formula is implicit because phase itself depends on gap.
def crit_residual(deg):
    t=quantities(deg)['halfphase'];arg=1-4*gamma/(np.pi*N*abs(np.sin(t)))
    return np.cos(np.deg2rad(deg))-arg
implicit=brentq(crit_residual,.1,80)
# Valid joint Gaussian covariance counterexample for C-polar gradient descent.
S=np.array([[1.,.9],[.9,1.]])
P=.01*np.diag([1.,10.]); U=np.diag([1.,-1.]); C=U@P
B=np.linalg.solve(S,P)
lam,vec=np.linalg.eigh((B+B.T)/2);g=vec[:,0]
block=np.block([[S,C.T],[C,S]])
eta=.1;loss0=float(g@g/2);loss1=float((g-eta*B@g)@(g-eta*B@g)/2)
# Single broad angular field: at J0 zero the matrix cross-covariance need not vanish.
ij=np.arange(3)[:,None]-np.arange(3)[None,:]
Si=j0(2*np.pi*spacing*ij);Ci=j0(2*np.pi*(d+spacing*ij))
# Trace gap > 0 with NORMAL A, from three orthogonal ULA angular modes.
ua=np.array([-2/3,0,2/3]);F=np.exp(1j*np.pi*np.arange(3)[:,None]*ua)/np.sqrt(3)
Cn=(F*np.exp(2j*np.pi*d*ua))@F.conj().T
# Nonseparable but zero gap, and even nonnormal A with zero gap.
Cz=.01*np.diag([1.,10.]); Bz=Cz@np.linalg.inv(S)
# Isospectral control: tests a noise-only causal explanation, not a new theorem.
control=[]
for name,Q in [('aligned',.5*np.eye(2)),('cancelled',.5*np.diag([1.,-1.]))]:
    sv=np.linalg.svd(Q,compute_uv=False)
    control.append(dict(name=name,singular_values=sv.tolist(),pinv_white_noise_factor=float(sum(1/sv**2)),delta=float((sum(sv)-abs(np.trace(Q)))/2),scalar=float(abs(np.trace(Q))/2),polar=float(sum(sv)/2)))
# Strictly positive C00, disjoint finite-width clusters: physical descent counterexample.
Sp,Cp=channel(14.5,5.,128)
Up,svp,Vhp=np.linalg.svd(Cp);Mp=Up@Vhp
Ap=np.linalg.solve(Sp.T,Cp.T).T;Bp=Ap.conj().T@Mp
lp,vp=np.linalg.eigh((Bp+Bp.conj().T)/2);gp=vp[:,0];step=.1
physical_counterexample=dict(gap_deg=14.5,halfwidth_deg=5.,C00_min_eig=float(np.linalg.eigvalsh(Sp)[0]),joint_covariance_min_eig=float(np.linalg.eigvalsh(np.block([[Sp,Cp.conj().T],[Cp,Sp]]))[0]),Herm_B_eigenvalues=lp.tolist(),rho=float(np.trace(Sp@Bp).real/3),eta=step,loss_before=float(np.vdot(gp,gp).real/2),loss_after=float(np.vdot(gp-step*Bp@gp,gp-step*Bp@gp).real/2))
summary={
'parameters':dict(N=N,spacing_lambda=spacing,d_lambda=d,center_deg=center,gamma=gamma,model='equal-power point clusters; steering and motion both cos(theta)'),
'selected':[quantities(x) for x in [0,1,5,10,14.5,18.5,20,30,critical,40]],
'critical_exact_deg':critical,'draft_implicit_root_deg':implicit,
'draft_rhs_at_14_5_deg':float(np.rad2deg(np.arccos(1-4*gamma/(np.pi*N*abs(np.sin(quantities(14.5)['halfphase'])))))),
'max_svd_closedform_error':max(abs(r['polar']-r['exact_point_polar']) for r in rows),
'max_polar_objective_error':max(abs(r['polar']-r['correct_objective']) for r in rows),
'lower_bound_violating_grid_points':sum(r['delta_space']+1e-12<r['draft_lower_bound'] for r in rows),
'finite_width_selected':[quantities(x,width) for width in [1.,5.] for x in [0.,14.5,40.]],
'quadrature_64_128_max_error':max(abs(quantities(x,w,64)['delta_space']-quantities(x,w,128)['delta_space']) for w in [1.,5.] for x in [0.,14.5,40.]),
'polar_descent_counterexample':dict(S=S.tolist(),C=C.tolist(),B=B.tolist(),hermitian_eigenvalues=lam.tolist(),joint_covariance_min_eigenvalue=float(np.linalg.eigvalsh(block)[0]),rho=float(np.trace(S@B)/np.trace(S)),delta=float((np.linalg.svd(C,compute_uv=False).sum()-abs(np.trace(C)))/np.trace(S)),gradient=g.tolist(),directional_inner_product=float(g@B@g),eta=eta,loss_before=loss0,loss_after=loss1),
'normal_positive_gap':dict(normality_commutator=float(np.linalg.norm(Cn@Cn.conj().T-Cn.conj().T@Cn)),delta=float((np.linalg.svd(Cn,compute_uv=False).sum()-abs(np.trace(Cn)))/3)),
'nonnormal_zero_gap':dict(commutator=float(np.linalg.norm(Bz@Bz.T-Bz.T@Bz)),delta=0.),
'isotropic_joint_field':dict(trace_rho=float(np.trace(Ci)/3),polar=float(np.linalg.svd(Ci,compute_uv=False).sum()/3),C00_min_eig=float(np.linalg.eigvalsh(Si)[0])),
'isospectral_noise_control':control,
'physical_polar_descent_counterexample':physical_counterexample,
'no_training':True,'runtime_seconds':time.perf_counter()-start,
}
(R/'numerical_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
fig,axs=plt.subplots(1,3,figsize=(14,4.2))
a=np.array([r['gap_deg'] for r in rows])
axs[0].plot(a,[r['polar'] for r in rows],label='Optimal polar main term');axs[0].plot(a,[r['scalar'] for r in rows],label='Best scalar phase');axs[0].plot(a,[r['draft_objective'] for r in rows],':',label='Draft reversed factor')
axs[1].plot(a,[r['delta_space'] for r in rows],label='Exact space gain');axs[1].plot(a,[r['draft_lower_bound'] for r in rows],'--',label='Claimed lower bound');axs[1].axhline(.15,color='k',ls=':',label='Threshold 0.15');axs[1].axvline(critical,color='g',ls=':',label=f'Crossing {critical:.2f} deg')
for width in [0.,1.,5.]:
 rr=rows if width==0 else [r for r in sens if r['halfwidth_deg']==width]
 axs[2].plot([r['gap_deg'] for r in rr],[r['delta_space'] for r in rr],label=f'Half-width {width:g} deg')
for ax in axs:
 ax.axvline(14.5,color='r',ls='--',alpha=.6,label='Claim 14.5 deg');ax.set_xlabel('Cluster separation (degrees)');ax.grid(alpha=.25);ax.legend(fontsize=7)
axs[0].set_ylabel('Normalized channel quantity');axs[1].set_ylabel('Delta_space');axs[2].set_ylabel('Delta_space')
fig.suptitle('3-element ULA, spacing 0.5 lambda, displacement 0.383 lambda, first cluster 35 deg')
fig.tight_layout();fig.savefig(R/'figures'/'channel_scan.png',dpi=180);fig.savefig(R/'figures'/'channel_scan.pdf');plt.close(fig)
print(json.dumps(summary,ensure_ascii=False,indent=2))
