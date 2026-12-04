"""Independent artifact, covariance, budget and saved-model checks; no retraining."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
import pathlib,json,csv,hashlib,subprocess,platform,datetime
import numpy as np
from scipy.special import j0,iv
R=pathlib.Path(__file__).resolve().parent
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
def unpack(z):return np.array(z['real'])+1j*np.array(z['imag'])
def cn(rng,shape):return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)
def analytic(sp,d):
    pos=np.arange(3)*.5;mu=np.deg2rad(35)
    def characteristic(x):
        if sp=='isotropic':return j0(2*np.pi*x)+0j
        k=2 if sp=='broad' else 50
        z=np.sqrt((k*np.cos(mu)-2j*np.pi*x)**2+(k*np.sin(mu))**2+0j)
        v=iv(0,z)/iv(0,k)
        return .7*v+.3*j0(2*np.pi*x) if sp=='broad' else v
    c=np.array([[characteristic(x-y) for y in pos] for x in pos])
    t=np.array([[characteristic(x-y-d) for y in pos] for x in pos])
    return c,t

frozen=json.loads((R/'freeze_manifest.json').read_text());changed=[]
for f,h in frozen['hashes'].items():
    if hashlib.sha256((R/f).read_bytes()).hexdigest()!=h:changed.append(f)
assert not changed,changed

u2=json.loads((R/'U2/results/primary.json').read_text());mat=np.load(R/'U2/results/matrices.npz')
worst_cov=0.;worst_metric=0.;worst_opt=0.
tab=list(csv.DictReader((R/'U2_table.csv').open()))
for i,c in enumerate(u2['geometries']):
    cov,t=analytic(c['spectrum'],c['d']);a=np.linalg.solve(cov.T,t.T).T
    worst_cov=max(worst_cov,float(np.linalg.norm(cov-mat[f'{i}_r0'])),float(np.linalg.norm(t-mat[f'{i}_rt'])))
    assert worst_cov<1e-10
    for method in ['polar','wpolar','diagu','shift','phase','pinv']:
        m=mat[f'{i}_{method}_M'];b=a.conj().T@m
        r=next(r for r in tab if r['spectrum']==c['spectrum'] and float(r['d'])==c['d'] and r['layer']=='exact_oracle' and r['method']==method)
        vals=[(np.trace(cov@b)/np.trace(cov)).real,np.linalg.norm(b-np.trace(b)*np.eye(3)/3),np.linalg.norm(m,2)]
        err=max(abs(v-float(r[k])) for v,k in zip(vals,['Re_rho_B','B0_fro','M_spectral_norm']));worst_metric=max(worst_metric,float(err))
        if method!='pinv':assert vals[-1]<=1+1e-12
        if method=='wpolar':
            worst_opt=max(worst_opt,abs(float(vals[0])-float(np.linalg.svd(t,compute_uv=False).sum()/np.trace(cov).real)))
        if method=='polar':assert abs(np.trace(b).real-np.linalg.svd(a,compute_uv=False).sum())<1e-9
    # Direct finite-field adjoint identity at overlap, independently of conditional A.
    if c['d']==.5:
        theta=np.linspace(0,2*np.pi,128,endpoint=False)
        f=np.exp(-1j*np.pi*np.arange(3)[:,None]*np.cos(theta))
        ret=f*np.exp(2j*np.pi*c['d']*np.cos(theta))
        assert np.linalg.norm(ret.conj().T@mat[f'{i}_shift_M']-f.conj().T@np.diag([1,1,0]))<1e-12
assert worst_metric<1e-9 and worst_opt<1e-9

rows_by={};worst_service=0.;keys_count={};clipping=[];pinv_identical={}
cfg=json.loads((R/'shared/configs/config.json').read_text())
for v,nwant in [('U3',336),('U4',144)]:
    rows=json.loads((R/v/'results/all_runs.json').read_text());rows_by[v]=rows
    keys={(r['seed'],r['geometry']['spectrum'],r['geometry']['displacement_lambda'],r['reverse_noise_variance'],r['method']) for r in rows}
    assert len(rows)==len(keys)==nwant;keys_count[v]=len(keys)
    test_cache={}
    for r in rows:
        sp=r['geometry']['spectrum'];seed=r['seed'];gkey=(seed,sp)
        if gkey not in test_cache:
            c,_=analytic(sp,0);ev,u=np.linalg.eigh(c);root=(u*np.sqrt(np.maximum(ev,0)))@u.conj().T
            rng=np.random.default_rng(cfg['test_seed_offset']+seed)
            inputs=rng.choice([-1.,1.],(cfg['test_samples'],3));labels=(inputs[:,0]*inputs[:,1]>0).astype(float)
            f=np.einsum('ij,bjn->bin',root,cn(rng,(cfg['test_samples'],3,2)))
            nf=cfg['forward_noise_std']*cn(rng,(cfg['test_samples'],3))
            test_cache[gkey]=(inputs,labels,f,nf)
        inputs,labels,f,nf=test_cache[gkey]
        w=np.array(r['final_W_real'])+1j*np.array(r['final_W_imag']);rx=np.array(r['final_receiver_w']);bias=r['final_receiver_b']
        x=inputs@w.T;x=x/np.maximum(1,np.linalg.norm(x,axis=1))[:,None]
        y=np.einsum('bmn,bn->bm',f,x)+nf;logits=np.tanh(abs(y)**2)@rx+bias
        ce=float(np.mean(np.logaddexp(0,logits)-labels*logits));worst_service=max(worst_service,abs(ce-r['service']['ce']))
        assert np.linalg.norm(w)<=cfg['encoder_frobenius_bound']+1e-12
        assert max(abs(np.r_[rx,bias]))<=4+1e-12
        cst=r['costs'];m=r['method'];cal=r['calibration']
        expected={'shift':(7680,0),'CSI':(7998,170624),'phase_64':(8000,73728),'diagu_64':(8000,73776)}.get(m,(8000,74016))
        assert (cst['rf_observations'],cst['control_bits'])==expected
        assert r['trace'][-1]['seen_samples']==(2666 if m=='CSI' else 3840)
        assert r['gain_quant_clips']==0 and r['mean_reverse_energy']<=1+1e-12
        if m in ['wpolar_64','polar_64','diagu_64']:
            mm=unpack(cal['M']);assert np.linalg.norm(mm.conj().T@mm-np.eye(3))<1e-12
        if m=='shift':
            assert cst['temporal_pairs']==0 and cst['seed_norm_bits']==0 and cst['correction_matrix_sharing_bits']==0
            assert cal['no_temporal_statistics_consumed'] and np.linalg.matrix_rank(unpack(cal['M']))==2
        if m=='wpolar_64':
            ah=unpack(cal['A']);cc=unpack(cal['Creg']);tt=unpack(cal['C10hat'])
            assert np.linalg.norm(cc@ah.conj().T-tt.conj().T)<1e-10
        if cal.get('matrix_clips',0):clipping.append({'experiment':v,'seed':seed,'spectrum':sp,'d':r['geometry']['displacement_lambda'],'noise':r['reverse_noise_variance'],'method':m,'clipped_components':cal['matrix_clips']})
    if v=='U3':
        for seed in sorted({r['seed'] for r in rows}):
            vals=[r['service']['ce'] for r in rows if r['seed']==seed and r['method']=='CSI']
            assert max(vals)-min(vals)<1e-12
assert worst_service<1e-10

# Recompute frozen primary contrasts directly from raw rows, including bootstrap bounds.
def stats(v):
    v=np.array(v);ix=np.random.default_rng(170999999).integers(0,8,(20000,8))
    return [v.mean(),*np.quantile(v[ix].mean(1),[.025,.975])]
rows=rows_by['U3'];ss=sorted({r['seed'] for r in rows});ix={(r['seed'],r['geometry']['displacement_lambda'],r['method']):r['service']['ce'] for r in rows}
pr=json.loads((R/'U3/results/primary.json').read_text())
for k,a,b in [('U3a','wpolar_64','polar_64'),('U3b','phase_64','shift'),('U3c','phase_64','diagu_64')]:
    dif=[sum(ix[s,d,a]-ix[s,d,b] for d in [.38,.4,.42])/3 for s in ss]
    assert np.max(abs(np.array(stats(dif))-np.r_[pr[k]['mean'],pr[k]['ci95']]))<1e-14
rows=rows_by['U4'];ss=sorted({r['seed'] for r in rows});ix={(r['seed'],r['geometry']['spectrum'],r['reverse_noise_variance'],r['method']):r['service']['ce'] for r in rows}
pr=json.loads((R/'U4/results/primary.json').read_text())
for sp in ['broad','isotropic']:
    case=pr[sp+('/0.5' if sp=='broad' else '/0.3')];vals=[]
    for n in [.0009,.01,.1]:
        dif=[ix[s,sp,n,'pinv_lo']-ix[s,sp,n,'polar_64'] for s in ss];vals.append(dif)
        assert np.max(abs(np.array(stats(dif))-np.r_[case['gaps'][str(n)]['mean'],case['gaps'][str(n)]['ci95']]))<1e-14
    assert np.max(abs(np.array(stats(np.array(vals[-1])-vals[0]))-np.r_[case['high_minus_low_gap']['mean'],case['high_minus_low_gap']['ci95']]))<1e-14
    pinv_identical[sp]=max(abs(ix[s,sp,n,'pinv_lo']-ix[s,sp,n,'pinv_64']) for s in ss for n in [.0009,.01,.1])
    for s in ss:
        for m in ['polar_64','pinv_64','pinv_lo']:
            rr=[r for r in rows if r['seed']==s and r['geometry']['spectrum']==sp and r['method']==m]
            assert all(r['calibration']['M']==rr[0]['calibration']['M'] for r in rr)

checks={'frozen_files_verified':len(frozen['hashes']),'row_counts':keys_count,'analytic_covariance_max_error':worst_cov,
        'U2_metrics_max_error':worst_metric,'wpolar_optimum_max_error':worst_opt,'saved_model_test_CE_max_error':worst_service,
        'primary_statistics_independently_recomputed':True,'budgets_verified':True,'CSI_copy_not_extra_replication':True,
        'noise_scan_same_calibration_matrices':True,'pinv_lo_vs_pinv64_max_CE_difference':pinv_identical,'clipping_records':clipping,
        'frozen_protocol_changed_files':changed}
dump(R/'NUMERICAL_CHECKS.json',checks)

# Inspect exit/log records, sessions, and only this task's worker processes.
reclaim=[];tmux='/opt/homebrew/bin/tmux';socket=str(R/'infra/t.sock')
ps=subprocess.check_output(['ps','-axo','pid=,ppid=,command='],text=True)
left=[line for line in ps.splitlines() if str(R) in line and any(k in line for k in ['launch.py','unitary.py','gtask.py'])]
assert not left,left
for v in ['U1','U2','U3','U4']:
    name=v.lower()+'-unitary';d=R/'infra/task_state'/name
    job=json.loads((d/'job.json').read_text());ex=json.loads((d/'exit.json').read_text());log=(d/'output.log').read_text();rt=json.loads((R/v/'results/runtime.json').read_text())
    assert ex['state']=='succeeded' and ex['exit_code']==0 and 'DONE '+v in log and 'Traceback' not in log
    alive=subprocess.run([tmux,'-f','/dev/null','-S',socket,'has-session','-t','='+name],capture_output=True,text=True).returncode==0
    assert not alive
    pid_record=[line for line in ps.splitlines() if line.strip().split(None,1)[0]==str(rt['pid'])]
    assert not pid_record,pid_record
    for file in ['job.json','exit.json','output.log']:(R/v/'results'/('protected_'+file)).write_bytes((d/file).read_bytes())
    item={'experiment':v,'host':platform.node(),'task':name,'exit_code':ex['exit_code'],'DONE_marker':True,
          'dedicated_session_live':False,'training_pid':rt['pid'],'training_pid_live':False,'leftover_workers':[],
          'resources_created':['dedicated tmux task session','local task records/logs','run-local socket'],
          'retained':'results, source, specifications, logs, exit records','other_user_resources_touched':False}
    reclaim.append(item)
    (R/v/'RECLAMATION.md').write_text('# 回收记录\n\n'+json.dumps(item,indent=2,ensure_ascii=False)+'\n')
    print(v,ex,log.strip().splitlines()[-1])
dump(R/'RECLAMATION.json',{'verified_at':datetime.datetime.now().astimezone().isoformat(),'jobs':reclaim,'task_owned_live_workers':left,'background_monitors_tunnels_services_created':False})

before=json.loads((R/'READONLY_HASHES_BEFORE.json').read_text());after={f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest() for f in before}
assert before==after
dump(R/'READONLY_HASHES_AFTER.json',after)
required=['VERDICT.md','MATH_U1.md','U2_table.csv','DEVIATIONS.md','BUDGET_LEDGER.csv','TEACHING_ANCHOR.md','SESSION_START.md','figures/U3.png','figures/U4.png','figures/plot.py','figures/U3_data.csv','figures/U4_data.csv']
assert all((R/p).is_file() and (R/p).stat().st_size>0 for p in required)
for v in ['U1','U2','U3','U4']:
    for f in ['SPEC.md','src/launch.py','REPORT.md','results/protected_output.log','results/protected_exit.json','RECLAMATION.md']:assert (R/v/f).is_file()
final={'passed':True,'numerical_checks':'NUMERICAL_CHECKS.json','readonly_files_unchanged':len(before),'frozen_files_verified':len(frozen['hashes']),
       'required_artifacts_present':required,'all_jobs_exit_zero':True,'sessions_and_processes_reclaimed':True,
       'scope':'Fixed nine-geometry U2, 336 U3 and 144 U4 runs; no added rescue experiments',
       'verified_at':datetime.datetime.now().astimezone().isoformat()}
dump(R/'FINAL_CHECK.json',final)
print(json.dumps(final,ensure_ascii=False))
