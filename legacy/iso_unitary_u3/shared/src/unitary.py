"""Task 7 frozen computations; all paths rooted inside this run."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import sys, pathlib, json, csv, time, hashlib, platform, traceback
import numpy as np
import experiment as X
K,L,G=X.K,X.L,X.G
R=pathlib.Path(__file__).resolve().parents[2]
SEEDS={'U2':list(range(170100000,170100008)), 'U3':list(range(170300000,170300008)), 'U4':list(range(170500000,170500008))}
CASES2=[('isotropic',d) for d in [.3,.38274,.4,.42,.5,.55]]+[('broad',.3),('broad',.5),('k50',.4)]
NEAR=[.38,.4,.42]
METHODS3=['phase_64','polar_64','wpolar_64','diagu_64','shift','pinv_64','CSI']
METHODS4=['polar_64','pinv_64','pinv_lo']
VARS=[.0009,.01,.1]

def dump(p,x):
    p.write_text(json.dumps(x,indent=2,allow_nan=False))
def csvwrite(p,rows):
    with p.open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def pack(x):return X.pack(x)
def shift(d):
    k=int(np.floor(d/.5+.5));m=np.zeros((3,3),complex)
    for i in range(3):
        if 0<=i+k<3:m[i+k,i]=1
    return m
def stats(v):
    v=np.asarray(v,float);assert v.shape==(8,) and np.isfinite(v).all()
    ix=np.random.default_rng(170999999).integers(0,8,(20000,8))
    return {'mean':float(v.mean()),'ci95':np.quantile(v[ix].mean(1),[.025,.975]).tolist(),
            'per_seed':v.tolist(),'positive_seeds':int((v>0).sum()),'negative_seeds':int((v<0).sum())}

def estimated(w):
    # Match the inherited estimator exactly; reuse its A, independently recover Creg.
    ah,_,_,info=L.fit_temporal(w,64,False)
    f,clips=G.qcomplex(w.cal_fhat[:64],L.C['channel_quant_bound'])
    raw=np.einsum('bmn,bln->ml',f,f.conj())/128-L.C['pilot_noise_std']**2*np.eye(3)
    cross=np.einsum('bmn,bln->ml',w.cal_bhat[:64],f.conj())/128
    reg=(raw+raw.conj().T)/2+L.C['calibration_ridge']*np.eye(3)
    eig,vec=np.linalg.eigh(reg);dc=np.maximum(eig,L.C['calibration_covariance_floor'])
    c=(vec*dc)@vec.conj().T
    assert np.linalg.norm(ah-cross@np.linalg.inv(c))<1e-10
    assert np.linalg.norm(c@ah.conj().T-cross.conj().T)<1e-10
    alpha=np.trace(cross)/dc.sum()
    info.update(Creg=pack(c),C10hat=pack(cross),estimated_rho=pack(alpha),channel_clips=clips)
    return ah,c,alpha,info

def correction(a,c,kind,d=None,alpha=None,quantized=False):
    h=a.conj().T;sv=np.linalg.svd(h,compute_uv=False);rank=3;clips=0
    if kind=='shift':m=shift(d)
    elif kind=='phase':m=np.exp(1j*np.angle(alpha))*np.eye(3)
    elif kind=='diagu':m=np.diag(np.exp(-1j*np.angle(np.diag(h))))
    else:
        target=c@h if kind=='wpolar' else h
        u,s,vh=np.linalg.svd(target)
        if kind in ['pinv','pinv_lo']:
            cut=.001 if kind=='pinv_lo' else .1;keep=s>cut*s[0];si=np.zeros_like(s);si[keep]=1/s[keep]
            m=(vh.conj().T*si)@u.conj().T;rank=int(keep.sum())
        else:m=vh.conj().T@u.conj().T
    exact=m.copy();reprojection=0.
    if quantized and kind not in ['shift','phase']:
        if kind=='diagu':
            phases=np.angle(np.diag(m));step=2*np.pi/65536
            phases=np.rint(phases/step)*step
            m=np.diag(np.exp(1j*phases))
        else:
            m,clips=G.qcomplex(m,32.)
            if kind in ['polar','wpolar']:
                u,_,vh=np.linalg.svd(m);new=u@vh;reprojection=float(np.linalg.norm(new-m));m=new
    return m,{'M':pack(m),'A':pack(a),'M_spectral_norm':float(np.linalg.norm(m,2)),
              'M_unquantized_spectral_norm':float(np.linalg.norm(exact,2)),
              'M_unitarity_error':float(np.linalg.norm(m.conj().T@m-np.eye(3))),
              'matrix_clips':clips,'rank':rank,'A_singular_values':sv.tolist(),
              'quantization_error_fro':float(np.linalg.norm(m-exact)),
              'unitary_reprojection_fro':reprojection,'quantized':quantized,
              'relative_cutoff':(.001 if kind=='pinv_lo' else .1) if kind.startswith('pinv') else None}

def metrics(g,m):
    b=g['a'].conj().T@m
    return {'Re_rho_B':float((np.trace(g['r0']@b)/np.trace(g['r0'])).real),
            'B0_fro':float(np.linalg.norm(b-np.trace(b)/3*np.eye(3))),
            'M_spectral_norm':float(np.linalg.norm(m,2))}

def preflight():
    out=K.verify()
    # Direct physical sign/conjugation test at exactly overlapping ports.
    th=np.arange(128)*2*np.pi/128
    s0=np.exp(-2j*np.pi*np.arange(3)[:,None]*.5*np.cos(th))/np.sqrt(128)
    st=s0*np.exp(2j*np.pi*.5*np.cos(th))
    err=float(np.linalg.norm(st.conj().T@shift(.5)-s0.conj().T@np.diag([1,1,0])))
    wrong=float(np.linalg.norm(st.conj().T@shift(.5).T-s0.conj().T@np.diag([1,1,0])))
    assert err<1e-12 and wrong>.1
    out.update(shift_overlap_adjoint_error=err,opposite_shift_error=wrong)
    g=X.geo('isotropic',.4);L.C['matrix_calibration_pairs']=64
    w=L.World(SEEDS['U2'][0],g,g['jr']);ah,c,al,_=estimated(w)
    alpha_old=L.fit_temporal(w,64,True)[0][0,0]
    assert abs(alpha_old-al)<1e-12
    for name in ['polar','wpolar','diagu']:
        m,ci=correction(ah,c,name,quantized=True)
        assert ci['M_unitarity_error']<1e-12
    # Singular/zero matrices: finite unitary extension and zero inverse support.
    for a in [np.zeros((3,3)),np.diag([1.,.1,0.])]:
        for kind in ['polar','wpolar','diagu','pinv','pinv_lo']:
            m,info=correction(a,np.eye(3),kind)
            assert np.isfinite(m).all()
            if kind in ['polar','wpolar','diagu']:assert np.linalg.norm(m.conj().T@m-np.eye(3))<1e-12
    p,_=correction(np.diag([1.,.1,0.]),np.eye(3),'pinv')
    assert np.linalg.norm(p-np.diag([1.,0.,0.]))<1e-12
    # Paired worlds differ only by the requested reverse-noise amplitude.
    L.C['reverse_noise_std']=.03;w1=L.World(SEEDS['U2'][0],g,g['jr'])
    L.C['reverse_noise_std']=np.sqrt(.1);w2=L.World(SEEDS['U2'][0],g,g['jr'])
    assert np.array_equal(w1._f,w2._f) and np.array_equal(w1.cal_bhat,w2.cal_bhat)
    assert np.linalg.norm(w2._nb*np.sqrt(.0009/.1)-w1._nb)<1e-12
    L.C['reverse_noise_std']=.03
    out.update(shared_A_Creg_verified=True,phase_estimator_match=True,unitary_decode=True,
               zero_singular_guards=True,strict_relative_cutoff=True,paired_noise_scaling=True)
    return out

def u1(p):
    # Fixed constructive check, no data-dependent search.
    q=np.diag([10.,1.]);theta=np.pi/3;w=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    h=q@w;c=np.array([[1.,-.9],[-.9,1.]])
    u,_,vh=np.linalg.svd(c@h);wp=vh.T@u.T
    vals={'polar':float(np.trace(c@h@w.T)), 'diagu':float(np.trace(c@h)),
          'wpolar':float(np.trace(c@h@wp)), 'nuclear_bound':float(np.linalg.svd(c@h,compute_uv=False).sum())}
    assert vals['diagu']>vals['polar'] and abs(vals['wpolar']-vals['nuclear_bound'])<1e-12
    dump(p/'results/constructive_check.json',vals);print('U1',vals,flush=True)

def u2(p):
    rows=[];tab=[];mats={};cases=[]
    for ix,(sp,d) in enumerate(CASES2):
        g=X.geo(sp,d);exact={}
        for kind in ['polar','wpolar','diagu','shift','phase','pinv']:
            m,ci=correction(g['a'],g['r0'],kind,d,g['alpha']);vals=metrics(g,m);exact[kind]=vals['Re_rho_B']
            tab.append(dict(spectrum=sp,d=d,layer='exact_oracle',method=kind,n=1,**vals))
            mats[f'{ix}_{kind}_M']=m
        tab.append(dict(spectrum=sp,d=d,layer='ideal_diagnostic',method='ideal_CSI',n=1,Re_rho_B=1.,B0_fro=0.,M_spectral_norm=None))
        for key in ['r0','rt','a','q']:mats[f'{ix}_{key}']=g[key]
        failures=[kind for kind in ['diagu','shift','phase'] if exact['polar']<exact[kind]-1e-10]
        if exact['wpolar']<exact['polar']-1e-10:failures.append('wpolar<polar')
        assert abs(exact['wpolar']-np.linalg.svd(g['r0']@g['a'].conj().T,compute_uv=False).sum()/3)<1e-9
        for seed in SEEDS['U2']:
            L.C.update(matrix_calibration_pairs=64,reverse_noise_std=.03)
            world=L.World(seed,g,g['jr']);ah,c,al,base=estimated(world)
            for kind in ['polar','wpolar','diagu','shift','phase','pinv']:
                m,ci=correction(ah,c,kind,d,al,True)
                vals=metrics(g,m);rows.append(dict(spectrum=sp,d=d,seed=seed,method=kind if kind=='shift' else kind+'_64',**vals,
                                                   matrix_clips=ci['matrix_clips'],channel_clips=base['channel_clips']))
                mats[f'{ix}_{seed}_{kind}_M']=m
            mats[f'{ix}_{seed}_Ahat']=ah;mats[f'{ix}_{seed}_Creg']=c
        means={}
        for method in ['polar_64','wpolar_64','diagu_64','shift','phase_64','pinv_64']:
            rr=[r for r in rows if r['spectrum']==sp and r['d']==d and r['method']==method]
            vals={key:float(np.mean([r[key] for r in rr])) for key in ['Re_rho_B','B0_fro','M_spectral_norm']}
            tab.append(dict(spectrum=sp,d=d,layer='estimated64_mean',method=method,n=8,**vals));means[method]=vals['Re_rho_B']
        fail64=[k for k in ['diagu_64','shift','phase_64'] if means['polar_64']<means[k]-1e-10]
        if means['wpolar_64']<means['polar_64']-1e-10:fail64.append('wpolar_64<polar_64')
        cases.append({'spectrum':sp,'d':d,'exact':exact,'exact_failures':failures,'estimated_mean':means,'estimated_failures':fail64})
    csvwrite(R/'U2_table.csv',tab);csvwrite(p/'results/by_seed.csv',rows);np.savez_compressed(p/'results/matrices.npz',**mats)
    dump(p/'results/primary.json',{'geometries':cases,'exact_failed_geometries':sum(bool(c['exact_failures']) for c in cases),
                                  'estimated_failed_geometries':sum(bool(c['estimated_failures']) for c in cases),'total':9})
    print('U2 completed',len(rows),flush=True)

def train(seed,g,method,world,var):
    K.C.update(optimizer='Adam',encoder_adam_lr=.025,receiver_adam_lr=.06,matrix_calibration_pairs=64,scalar_calibration_pairs=64)
    if method=='CSI':
        aa=np.eye(3);m=np.eye(3);alpha=1.;info={};internal='csi_rf_budget'
    elif method=='shift':
        aa=np.zeros((3,3));m,info=correction(aa,np.eye(3),'shift',g['info']['displacement_lambda'])
        alpha=1.;internal='shift_zero'
        info.update(no_temporal_statistics_consumed=True,fixed_public_normalizer=float(8*np.sqrt(3)))
    else:
        aa,c,al,base=estimated(world)
        kind=method[:-3] if method.endswith('_64') else method
        m,info=correction(aa,c,kind,g['info']['displacement_lambda'],al,True)
        # Main kernel already handles scalar phase at Tx with exactly inherited gain scaling.
        if kind=='phase':alpha=np.exp(1j*np.angle(al));m=np.eye(3);internal='scalar_est'
        else:alpha=1.;internal='matrix_est'
        info.update({k:v for k,v in base.items() if k not in ['matrix_clips','rank','singular_values']})
    def fit(*args,**kwargs):return aa,m,alpha,info
    K.fit_temporal=fit
    row=K.train(world,seed,f"{g['info']['spectrum']}/{g['info']['displacement_lambda']}",internal,g['a'])
    row.update(method=method,geometry=g['info'],reverse_noise_variance=var,optimizer='Adam')
    costs=row['costs']
    if method=='diagu_64':
        costs['correction_matrix_sharing_bits']=48;costs['control_bits']-=240
    costs.update(calibration_used=method not in ['shift','CSI'],oracle_statistics=False,
                 test_forward_evaluations=K.C['test_samples'],encoder_updates=int(np.ceil(costs['training_labels']/K.C['batch_size'])),
                 zero_digital_feedback=method=='shift')
    for rate in [1,16,64]:costs[f'serial_slots_if_{rate}_bits_per_rf_duration']=costs['rf_observations']+costs['control_bits']/rate
    expected={'CSI':(7998,170624),'shift':(7680,0),'phase_64':(8000,73728),'diagu_64':(8000,73776)}.get(method,(8000,74016))
    assert (costs['rf_observations'],costs['control_bits'])==expected
    assert row['gain_quant_clips']==0 and row['mean_reverse_energy']<=1+1e-12
    return row

def contrast(rows,seeds,cases,a,b,var=.0009):
    lookup={(r['seed'],r['geometry']['spectrum'],r['geometry']['displacement_lambda'],r['reverse_noise_variance'],r['method']):r['service']['ce'] for r in rows}
    return stats([np.mean([lookup[(s,sp,d,var,a)]-lookup[(s,sp,d,var,b)] for sp,d in cases]) for s in seeds])

def u3(p):
    rows=[]
    for d in NEAR+[.5,.55,.7]:
        g=X.geo('isotropic',d)
        for seed in SEEDS['U3']:
            L.C.update(matrix_calibration_pairs=64,reverse_noise_std=.03)
            world=L.World(seed,g,g['jr'])
            for method in METHODS3:rows.append(train(seed,g,method,world,.0009))
        dump(p/'results/partial_runs.json',rows);print('U3',d,len(rows),flush=True)
    dump(p/'results/all_runs.json',rows)
    cases=[('isotropic',d) for d in NEAR]
    out={'U3a':contrast(rows,SEEDS['U3'],cases,'wpolar_64','polar_64'),
         'U3b':contrast(rows,SEEDS['U3'],cases,'phase_64','shift'),
         'U3c':contrast(rows,SEEDS['U3'],cases,'phase_64','diagu_64')}
    out['U3a']['passed']=out['U3a']['ci95'][1]<=.02
    for k in ['U3b','U3c']:out[k]['passed']=out[k]['mean']>=.02 and out[k]['ci95'][0]>0
    dump(p/'results/primary.json',out)

def u4(p):
    rows=[]
    for sp,d in [('broad',.5),('isotropic',.3)]:
        g=X.geo(sp,d)
        for var in VARS:
            for seed in SEEDS['U4']:
                L.C.update(matrix_calibration_pairs=64,reverse_noise_std=float(np.sqrt(var)))
                world=L.World(seed,g,g['jr'])
                for method in METHODS4:rows.append(train(seed,g,method,world,var))
            dump(p/'results/partial_runs.json',rows);print('U4',sp,d,var,len(rows),flush=True)
    dump(p/'results/all_runs.json',rows);out={}
    for sp,d in [('broad',.5),('isotropic',.3)]:
        dd=[contrast(rows,SEEDS['U4'],[(sp,d)],'pinv_lo','polar_64',var) for var in VARS]
        delta=stats(np.array(dd[-1]['per_seed'])-dd[0]['per_seed'])
        out[f'{sp}/{d}']={'gaps':dict(zip(map(str,VARS),dd)),'high_minus_low_gap':delta,
                          'endpoint_falsifier':dd[-1]['mean']<=dd[0]['mean'],
                          'monotonic':all(dd[i+1]['mean']>=dd[i]['mean'] for i in range(2))}
    dump(p/'results/primary.json',out)

def main(v):
    p=R/v;start=time.time()
    for f,h in json.loads((R/'freeze_manifest.json').read_text())['hashes'].items():
        assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h,f
    try:
        dump(p/'results/preflight.json',preflight())
        {'U1':u1,'U2':u2,'U3':u3,'U4':u4}[v](p)
        dump(p/'results/runtime.json',{'host':platform.node(),'pid':os.getpid(),'experiment':v,'wall_seconds':time.time()-start})
    except BaseException:
        (p/'results/failure.txt').write_text(traceback.format_exc());raise
    print('DONE',v,time.time()-start,flush=True)
if __name__=='__main__':main(sys.argv[1])
