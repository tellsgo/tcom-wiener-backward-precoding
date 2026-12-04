"""Narrowband EXP_T2 geometry + exact Jakes Gaussian block sampling."""
import math
import numpy as np
from scipy.special import j0,jn_zeros
from scipy.optimize import brentq
from common import C,R,gen,dump

def root(a):
    w,v=np.linalg.eigh((a+a.conj().T)/2)
    assert w.min()>-1e-9,(w.min(),a.shape)
    return (v*np.sqrt(np.maximum(w,0)))@v.conj().T

def cdl_geometry(seed,profile):
    spec=C['profiles'][profile];table=np.array(spec['table']);nc=len(table)
    angles=table[:,3:,None]+np.array(spec['spreads'])[None,:,None]*np.array(C['ray_offsets'])
    rr=gen(seed,'coupling_'+profile);perms=np.empty((nc,4,20),int)
    for n in range(nc):
        for col in range(4):
            perm=np.arange(20) if col==1 else rr.permutation(20)
            perms[n,col]=perm;angles[n,col]=angles[n,col,perm]
    angles[:,[2,3]]%=360;angles[:,[2,3]]=np.where(angles[:,[2,3]]>180,360-angles[:,[2,3]],angles[:,[2,3]])
    aod,aoa,zod,zoa=[np.deg2rad(angles[:,i,:]).reshape(-1) for i in range(4)]
    rx=np.stack([np.sin(zoa)*np.cos(aoa),np.sin(zoa)*np.sin(aoa),np.cos(zoa)],1)
    tx=np.stack([np.sin(zod)*np.cos(aod),np.sin(zod)*np.sin(aod),np.cos(zod)],1)
    ar=np.exp(1j*np.pi*np.arange(4)[:,None]*rx[:,1]);at=np.exp(1j*np.pi*np.arange(4)[:,None]*tx[:,1])
    p=10**(table[:,2]/10);p/=p.sum();pr=np.repeat(p/20,20)
    kernel=np.einsum('ir,jr,r->rij',ar,at,np.sqrt(pr))
    return dict(ar=ar,at=at,pr=pr,nu=rx[:,0],nu_x=rx[:,0],nu_y=rx[:,1],kernel=kernel,angles_deg=angles,permutations=perms)

def cdl_stats(g,d):return (g['ar']*(g['pr']*np.exp(2j*np.pi*d*g['nu'])))@g['ar'].conj().T

def wait_d(g,d):
    nu=g['nu'];pr=g['pr']
    def rho(x):return float(np.sum(pr*np.cos(2*np.pi*x*nu)))
    def deriv(x):return float(-2*np.pi*np.sum(pr*nu*np.sin(2*np.pi*x*nu)))
    grid=np.linspace(d,d+3,C['wait_search_points']);der=np.array([deriv(x) for x in grid])
    ix=np.where((der[:-1]<0)&(der[1:]>=0))[0]
    roots=[brentq(deriv,grid[i],grid[i+1],xtol=1e-13) for i in ix]
    valid=[x for x in roots if rho(x)<0]
    if not valid:raise RuntimeError('No negative local minimum in frozen wait window')
    return valid[0]

def tdl_cov():
    theta=np.arange(4096)*2*np.pi/4096
    w=np.exp(2*np.cos(theta-np.deg2rad(35)));w=.3*w/w.sum()+.7/4096
    a=np.exp(-1j*np.pi*np.arange(4)[:,None]*np.cos(theta))
    return (a*w)@a.conj().T

def stats(c00,c10):
    u,sv,vh=np.linalg.svd(c10);tr=float(np.trace(c00).real)
    m=u@vh if np.linalg.norm(c10)>0 else np.eye(4,dtype=complex)
    phase=np.exp(1j*np.angle(np.trace(c10))) if np.linalg.norm(c10)>0 else 1.+0j
    return dict(R=float(abs(np.trace(c10))/tr),P=float(sv.sum()/tr),trace_C00=tr,unitarity_error=float(np.linalg.norm(m.conj().T@m-np.eye(4)))),m,phase*np.eye(4)

def make_bank(seed,cell,dest):
    dest.mkdir(parents=True,exist_ok=True);path=dest/f'{cell}_{seed}.npz'
    if path.exists():return path
    n=C['epochs']*(50000//C['batch']);block=C['block_updates'];nf=(n+block-1)//block
    lam=C['light_speed_mps']/C['carrier_hz'];speed=1. if cell=='TDL' else int(cell.split('_')[2])/3.6
    step=speed*C['cycle_s']/lam;d=float(jn_zeros(0,1)[0]/(2*np.pi)) if cell=='TDL' else speed*C['tau_s']/lam
    f=gen(seed,'fields_'+cell);posgen=gen(seed,'positions_'+cell);te=gen(seed,'test_channels_'+cell)
    H=np.empty((n,3,4,4),complex);extra={}
    if cell=='TDL':
        c00=tdl_cov();c10=np.zeros((4,4),complex);dw=.61;fac=root(c00)
        times=(np.arange(block)[:,None]*step+np.array([0,d,dw])).reshape(-1)
        tfac=root(j0(2*np.pi*(times[:,None]-times)))
        def cn(rr,shape):return (rr.normal(size=shape)+1j*rr.normal(size=shape))/np.sqrt(2)
        for field in range(nf):
            z=cn(f,(block*3,4,4));a=np.einsum('tu,uij->tij',tfac,z);a=np.einsum('ri,tij->trj',fac,a)
            length=min(block,n-field*block);H[field*block:field*block+length]=a.reshape(block,3,4,4)[:length]
        Htest=np.einsum('ri,tij->trj',fac,cn(te,(20,4,4)));extra.update(time_points=times,time_covariance=j0(2*np.pi*(times[:,None]-times)))
    else:
        g=cdl_geometry(seed,cell.split('_')[1]);dw=wait_d(g,d);c00=cdl_stats(g,0);c10=cdl_stats(g,d)
        phases=f.uniform(-np.pi,np.pi,(nf,len(g['nu'])));positions=posgen.uniform(0,100,nf)
        for field in range(nf):
            length=min(block,n-field*block)
            loc=positions[field]+np.arange(length)[:,None]*step+np.array([0,d,dw])[None,:]
            z=np.exp(1j*(phases[field]+2*np.pi*loc[...,None]*g['nu']))
            H[field*block:field*block+length]=np.einsum('tkr,rij->tkij',z,g['kernel'])
        tphase=te.uniform(-np.pi,np.pi,(20,len(g['nu'])));tpos=te.uniform(0,100,20)
        Htest=np.einsum('tr,rij->tij',np.exp(1j*(tphase+2*np.pi*tpos[:,None]*g['nu'])),g['kernel'])
        extra.update(g);extra.update(field_phases=phases,field_positions=positions,test_phases=tphase,test_positions=tpos)
    info,m,p=stats(c00,c10);info.update(seed=seed,cell=cell,d_lambda=d,wait_d_lambda=dw,extra_wait_s=(dw-d)*lam/speed,speed_mps=speed,field_count=nf)
    rows=[dict(field=k,start_update=k*block,updates=min(block,n-k*block),**info) for k in range(nf)]
    dump(dest/f'{cell}_{seed}_stats.json',dict(summary=info,fields=rows))
    np.savez_compressed(path,H=H.astype(np.complex64),Htest=Htest.astype(np.complex64),C00=c00,C10=c10,unitary=m,phase=p,**extra)
    return path
