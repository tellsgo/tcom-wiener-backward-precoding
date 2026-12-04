"""Post-computation summaries only; no selection or new training."""
import os
os.environ['MPLCONFIGDIR']=str(__import__('pathlib').Path(__file__).resolve().parent/'figures/mpl_cache')
import pathlib,json,csv,sys
import numpy as np
R=pathlib.Path(__file__).resolve().parent
sys.dont_write_bytecode=True
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
def csvwrite(p,rr):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def stat(v):
    v=np.asarray(v,float);ix=np.random.default_rng(170999999).integers(0,8,(20000,8))
    return {'mean':float(v.mean()),'lo':float(np.quantile(v[ix].mean(1),.025)),'hi':float(np.quantile(v[ix].mean(1),.975))}
def unpack(z):return np.array(z['real'])+1j*np.array(z['imag'])

ledger=[];raws={};summaries={}
for v in ['U3','U4']:
    raw=json.loads((R/v/'results/all_runs.json').read_text());raws[v]=raw
    flat=[]
    for row in raw:
        cal=row['calibration'];c=row['costs'];g=row['geometry']
        flat.append(dict(seed=row['seed'],spectrum=g['spectrum'],d=g['displacement_lambda'],noise_variance=row['reverse_noise_variance'],
                         method=row['method'],ce=row['service']['ce'],accuracy=row['service']['accuracy'],
                         M_norm=cal.get('M_spectral_norm'),M_unquantized_norm=cal.get('M_unquantized_spectral_norm'),
                         M_rank=int(np.linalg.matrix_rank(unpack(cal['M']),tol=1e-8)) if 'M' in cal else None,
                         pinv_retained_rank=cal.get('rank') if row['method'].startswith('pinv') else None,
                         matrix_clips=cal.get('matrix_clips',0),channel_clips=cal.get('channel_clips',0),
                         gain_clips=row['gain_quant_clips'],mean_reverse_energy=row['mean_reverse_energy']))
        ledger.append(dict(experiment=v,layer='training',seed=row['seed'],spectrum=g['spectrum'],d=g['displacement_lambda'],
                           noise_variance=row['reverse_noise_variance'],method=row['method'],oracle=False,
                           temporal_pairs=c['temporal_pairs'],calibration_RF=c['temporal_calibration_pilot_observations'],
                           current_CSI_pilot_RF=c['current_csi_pilot_observations'],forward_training_RF=c['forward_data_observations'],
                           reverse_training_RF=c['reverse_seed_observations'],total_RF=c['rf_observations'],
                           channel_sharing_bits=c['calibration_channel_sharing_bits'],correction_sharing_bits=c['correction_matrix_sharing_bits'],
                           norm_bits=c['seed_norm_bits'],gradient_bits=c['digital_gradient_bits'],total_bits=c['control_bits'],
                           training_examples=c['training_labels'],test_forward_evaluations=c['test_forward_evaluations'],
                           shared_pilot_group=f"{v}/{row['seed']}/{g['spectrum']}/{g['displacement_lambda']}",
                           note='Per-arm deployment accounting; simulated pilots reused for paired comparisons'))
    csvwrite(R/v/'results/RAW_METRICS.csv',flat)
    keys=sorted({(r['spectrum'],r['d'],r['noise_variance'],r['method']) for r in flat})
    summary=[]
    for sp,d,n,m in keys:
        rr=sorted([r for r in flat if (r['spectrum'],r['d'],r['noise_variance'],r['method'])==(sp,d,n,m)],key=lambda r:r['seed'])
        s=stat([r['ce'] for r in rr]);summary.append(dict(spectrum=sp,d=d,noise_variance=n,method=m,n=8,ce=s['mean'],lo=s['lo'],hi=s['hi'],
                                                         accuracy=float(np.mean([r['accuracy'] for r in rr])),matrix_clips=sum(r['matrix_clips'] for r in rr)))
    csvwrite(R/v/'results/SUMMARY.csv',summary);summaries[v]=summary
    csvwrite(R/'figures'/f'{v}_data.csv',flat)

# U2 costs: exact statistics are privileged diagnostics, not free deployments.
u2=json.loads((R/'U2/results/primary.json').read_text());template={k:None for k in ledger[0]}
refs=[]
for case in u2['geometries']:
    for method in ['polar','wpolar','diagu','shift','phase','pinv','ideal_CSI']:
        r=dict(template);r.update(experiment='U2',layer='exact_oracle' if method!='ideal_CSI' else 'ideal_diagnostic',
                                 spectrum=case['spectrum'],d=case['d'],method=method,oracle=True,note='Exact-statistic diagnostic; cost NA, not zero-cost deployment')
        if method=='shift':
            r.update(oracle=False,temporal_pairs=0,calibration_RF=0,channel_sharing_bits=0,correction_sharing_bits=0,total_bits=0,note='Geometry-only operator; no training in U2')
        ledger.append(r)
    for seed in range(170100000,170100008):
        refs.append(dict(spectrum=case['spectrum'],d=case['d'],seed=seed,method='ideal_CSI',Re_rho_B=1.,B0_fro=0.,M_spectral_norm=None,note='Same ideal reference repeated, not independent measured CSI'))
        for m in ['polar_64','wpolar_64','diagu_64','shift','phase_64','pinv_64']:
            share=48 if m=='diagu_64' else (288 if m in ['polar_64','wpolar_64','pinv_64'] else 0)
            r=dict(template);r.update(experiment='U2',layer='estimated64',seed=seed,spectrum=case['spectrum'],d=case['d'],method=m,oracle=False,
                                     temporal_pairs=0 if m=='shift' else 64,calibration_RF=0 if m=='shift' else 320,
                                     channel_sharing_bits=0 if m=='shift' else 12288,correction_sharing_bits=share,
                                     total_RF=0 if m=='shift' else 320,total_bits=0 if m=='shift' else 12288+share,
                                     shared_pilot_group=f"U2/{seed}/{case['spectrum']}/{case['d']}",note='Operator evaluation only; same 64-pair realization shared across fitted methods')
            ledger.append(r)
csvwrite(R/'U2/results/ideal_CSI_by_seed.csv',refs)
csvwrite(R/'BUDGET_LEDGER.csv',ledger)

# All paired per-geometry comparisons, retaining the eight seed differences.
for v in ['U3','U4']:
    rows=raws[v];seeds=sorted({r['seed'] for r in rows});keys=sorted({(r['geometry']['spectrum'],r['geometry']['displacement_lambda'],r['reverse_noise_variance']) for r in rows})
    ix={(r['seed'],r['geometry']['spectrum'],r['geometry']['displacement_lambda'],r['reverse_noise_variance'],r['method']):r['service']['ce'] for r in rows}
    comps=[]
    pairs=[('wpolar_64','polar_64'),('phase_64','shift'),('phase_64','diagu_64'),('shift','polar_64'),('shift','CSI')] if v=='U3' else [('pinv_lo','polar_64'),('pinv_64','polar_64'),('pinv_lo','pinv_64')]
    for sp,d,n in keys:
        for a,b in pairs:
            dif=[ix[s,sp,d,n,a]-ix[s,sp,d,n,b] for s in seeds];s=stat(dif)
            comps.append(dict(spectrum=sp,d=d,noise_variance=n,contrast=a+' minus '+b,**s,per_seed=json.dumps(dif)))
    csvwrite(R/v/'results/PAIRED_COMPARISONS.csv',comps)

p3=json.loads((R/'U3/results/primary.json').read_text());p4=json.loads((R/'U4/results/primary.json').read_text())
def fmt(p):return f"{p['mean']:.6f} [{p['ci95'][0]:.6f}, {p['ci95'][1]:.6f}]"
half=[r for r in summaries['U3'] if r['d']==.5];halfby={r['method']:r for r in half}
u3report=['# U3：近零训练\n','八个独立种子，三个位移先在种子内平均；双侧95%配对bootstrap。未进行多终点错误率校正。\n',
          '|终点|差值定义|均值 [95%CI]|判定|','|---|---|---|---|',
          f"|U3a|wpolar − polar|{fmt(p3['U3a'])}|通过0.02非劣界|",
          f"|U3b|phase − shift|{fmt(p3['U3b'])}|通过改善线，8/8种子改善|",
          f"|U3c|phase − diagu|{fmt(p3['U3c'])}|触发证伪线，8/8种子恶化|",'\n## 阵元重合点 d=0.5（描述性）\n',
          '|方法|CE均值|准确率|','|---|---:|---:|']
u3report += [f"|{x['method']}|{x['ce']:.6f}|{100*x['accuracy']:.3f}%|" for x in half]
u3report += ['\nshift保留两个原端口的种子，因 st[i+1]=s0[i]，在精确重合点 H1ᴴM=H0ᴴ diag(1,1,0)。它并不恢复第三个端口，也不等同CSI。即便如此，本任务最终CE接近polar/CSI；未预注册它与CSI的等效检验，不能写成已证明等效。',
             '\nshift为严格0数字bit实现：发送Mδ/(8√3)，模拟回程后乘同一公开常数。其它物理方法有每例16bit范数反馈。所有方法都满足瞬时种子发射功率≤1，shift没有将省下的320导频RF用于增加训练。',
             '\nU3a只是非劣，不是证明wpolar训练显著优于polar；U3c的失败不否定U1，因为逐端口校正不最大化加权迹。全部336条运行见results/all_runs.json，逐种子和逐几何见RAW_METRICS.csv、SUMMARY.csv、PAIRED_COMPARISONS.csv；图见../figures/U3.png。']
(R/'U3/REPORT.md').write_text('\n'.join(u3report)+'\n')

u4report=['# U4：噪声扫描\n','D=CE(pinv_lo)−CE(polar_64)，正数才是pinv_lo劣势。每几何独立单位n=8；三个噪声档复用同一批导频和基础随机流。\n',
          '|几何|D(.0009)|D(.01)|D(.1)|端点差 [95%CI]|判定|','|---|---:|---:|---:|---|---|']
for name,c in p4.items():
    vals=[c['gaps'][str(v)]['mean'] for v in [.0009,.01,.1]]
    u4report.append(f"|{name}|{vals[0]:.6f}|{vals[1]:.6f}|{vals[2]:.6f}|{fmt(c['high_minus_low_gap'])}|"+('触发端点证伪线；非单调|' if c['endpoint_falsifier'] else '本设定三档均值单调增大|'))
u4report += ['\n宽谱0.5触发任务书按均值定义的证伪线；端点差的95%区间含0，不能说已经证明总体劣势随噪声显著下降。该几何的原始配对差受种子170500005影响很大：三个噪声档pinv_lo CE分别为0.853706、0.912458、0.794049，全部保留。',
             '\n这个种子的未量化逆矩阵谱范数92.926776，固定bound32的16bit矩阵编解码使3个实/虚分量截幅；解码后范数60.511767。三档重复使用这同一矩阵，因此原始表总截幅计数为9，不是9个独立失效矩阵。其余方法未发生矩阵截幅。不得据此给出无量化理想伪逆的单调性结论，也不在触发证伪后扩大传输范围救结论。',
             '\n各向同性0.3的端点差为正、8/8种子均为正，但其量级仅约0.0013 CE。该几何8个种子在两种截断下均保留全部3个奇异模态，pinv_lo与pinv_64的解码矩阵及CE完全相同；这里的噪声扫描不能区分两个截断阈值。全部144条运行、pinv_64对照、不利种子和完整区间见results/；图见../figures/U4.png。']
(R/'U4/REPORT.md').write_text('\n'.join(u4report)+'\n')

u2report=['# U2：主项与残余尺寸\n',f"精确统计完整排序在{9-u2['exact_failed_geometries']}/9几何成立，{u2['exact_failed_geometries']}/9失败；未触发≥5/9多数失败线，但全称顺序已经不成立。wpolar在全部9个精确几何达到核范数上界。\n",
          '|几何|polar|wpolar|diagu|shift|phase|违反polar下界的项|','|---|---:|---:|---:|---:|---:|---|']
for c in u2['geometries']:
    e=c['exact'];u2report.append('|'+f"{c['spectrum']}/{c['d']}|"+'|'.join(f'{e[k]:.9f}' for k in ['polar','wpolar','diagu','shift','phase'])+'|'+(', '.join(c['exact_failures']) or '无')+'|')
u2report += [f"\n同64对、解码后的部署均值完整排序在{u2['estimated_failed_geometries']}/9几何失败（与精确层分开报告）；有限导频目标并非真实统计目标。表格含两层，完整B0与M范数见../U2_table.csv，所有8种子见results/by_seed.csv，全部复矩阵见results/matrices.npz。",
             '\nCSI利用当前信道导频，不存在与这些静态接收校正完全同义的M；U2只列ideal_CSI的B=I、B0=0、M范数NA。重复种子的恒定理想参照在ideal_CSI_by_seed.csv，不算新的独立样本。实际付费CSI仅在U3训练中比较。',
             '\nU2没有用最终CE决定排序或选择统计层，亦没有把pinv放入谱范数≤1的优化族。']
(R/'U2/REPORT.md').write_text('\n'.join(u2report)+'\n')
(R/'U1/REPORT.md').write_text('# U1\n\n核范数最优性证明成立，详见../MATH_U1.md。固定反例给polar分子11、diagu分子12.514806、wpolar分子13.660527；说明未加权最优不能推出polar的加权主项≥diagu。构造数值见results/constructive_check.json。\n')

(R/'DEVIATIONS.md').write_text('''# 执行解释、偏差与限制

1. 没有改变冻结后的种子、几何、方法、阈值或终点；无救援网格、无丢弃种子、无数值运行失败。冻结清单最终逐文件回核。
2. **零反馈歧义事前处理**：任务要求shift为0控制bit，旧代码含每例16bit范数。冻结时选定固定公开上界模拟幅度传输，保证总数字反馈确实为0；因此shift与其它臂的噪声恢复机制不同，不能宣称所有成本、种子能量相同。代码差异见shared/kernel_changes.diff。
3. wpolar_64的C00未在任务书指定估计规则，事前选与原Ahat一致的Creg，无真协方差泄漏。diagu按3×16bit相位共享，不把完整3×3矩阵免费传输。
4. U2的“上述校正”混合了精确最优性与64对估计。事前分别冻结exact与estimated64_mean两层，主数学顺序用精确统计，部署数值另报；ideal_CSI是特权诊断，M范数记NA。所有数据保留，两个层次都未达到多数失败线。
5. pinv_lo延用前轮矩阵bound32/16bit部署。宽谱种子170500005发生3分量截幅（跨三噪声档记9次），显著影响最终CE。当前判定只涵盖这套部署规则，不外推到无截幅理想逆。按停止规则不扩传输范围重跑。
6. 原始calibration.rank对非pinv方法只是构造函数的默认诊断字段，不能当作shift真实秩；shift实际秩为2。RAW_METRICS.csv另用矩阵直接计算M_rank。原始floor_count来自继承估计器未使用的旧校正，不能解释为新pinv截断数；新pinv使用relative_cutoff、rank与A_singular_values。原始记录未覆写。
7. 8个种子是独立单位；几何、方法、噪声档共享随机流形成配对，不增加n。区间为预设双侧95%bootstrap，未作多终点校正；“非劣通过”不等于“显著更优”。
8. 长任务入口从前轮复制到本run，socket改用本run内短相对路径以避免macOS路径长度限制。未读取任何skill；唯一禁止目录访问是任务书授权的terminal-workflow/README.md。未调用其他模型或会话。
''')

(R/'TEACHING_ANCHOR.md').write_text('''# 从这轮证据记住什么

接收端M先改变种子，再进入Aᴴ，因此有效算子是AᴴM。该任务主项按C00加权；把普通迹做大和把这个主项做大是两个问题。wpolar严格解后一个问题，polar严格解前一个问题。

“逐端口把自身相位校正好”忽略跨端口耦合。这里diagu在近零点没有达到训练改善线，三个近零点种子内平均反而恶化0.269805 CE。不能从酉性推训练优越性。

沿阵正位移在本符号约定下使回程第i+1个端口重合于原第i个端口。种子应向更大索引移动；d=.5时H1ᴴM=H0ᴴdiag(1,1,0)，清楚显示它保存什么、丢弃什么。零反馈不是零噪声：不传范数就要用公开幅度界，并承受恢复噪声的代价。尽管如此，这一小任务的shift近零改善0.257031 CE。

U1的核范数结论不约束残余项、估计误差、优化器与最终CE。U3只支持wpolar相对polar在0.02界内非劣，没有证明训练更好。

噪声功率随逆范数放大，不意味着最终CE差必然随噪声单调。宽谱预言在固定部署下失败，且一个截幅种子影响明显。先留下这个失败，再决定未来是否值得另设无截幅实验；不能在本轮修改边界把失败洗掉。
''')

verdict=f'''# U1–U4 判定

运行目录：`{R}`。数值差均为CE；方括号是8种子配对bootstrap双侧95%区间。完整训练480条（U3 336、U4 144），无丢弃、无调参。判定限于冻结设定。

|命题|判定与关键数字|证据|
|---|---|---|
|U1|证明成立：max Re tr(XM)=‖X‖_*；wpolar最大化加权主项，polar最大化未加权迹，不能推出polar≥diagu/shift/phase。|[证明](MATH_U1.md)、[固定构造](U1/results/constructive_check.json)|
|U2|精确完整排序7/9成立、2/9例外，未触发“多数失败”线；全称顺序不成立。wpolar在9/9达到主项上界。例：isotropic/.38274 shift .579219>polar .575737；k50/.4 phase .979248>polar .870721。部署均值4/9有例外。|[主表](U2_table.csv)、[报告](U2/REPORT.md)、[逐种子](U2/results/by_seed.csv)|
|U3|a通过非劣：wpolar−polar {fmt(p3['U3a'])}；b通过改善线：phase−shift {fmt(p3['U3b'])}；c触发证伪线：phase−diagu {fmt(p3['U3c'])}，8/8恶化。d=.5时shift CE={halfby['shift']['ce']:.6f}，polar={halfby['polar_64']['ce']:.6f}，CSI={halfby['CSI']['ce']:.6f}（描述性）。|[主终点](U3/results/primary.json)、[全部训练](U3/results/all_runs.json)、[图](figures/U3.png)|
|U4|双几何单调预言在本部署下被证伪：宽谱/.5的pinv_lo−polar为.092186→.099217→.084600，最大噪声不大于最小；端点差{fmt(p4['broad/0.5']['high_minus_low_gap'])}，不能声称显著下降。isotropic/.3为.003031→.003122→.004318，符合三档均值单调。|[主终点](U4/results/primary.json)、[全部训练](U4/results/all_runs.json)、[限制与截幅](U4/REPORT.md)、[图](figures/U4.png)|

shift为严格0数字反馈，采用公开固定幅度界；其它物理方法保留每例16bit范数反馈。每臂导频、RF、矩阵/相位共享与控制bit分别见[BUDGET_LEDGER.csv](BUDGET_LEDGER.csv)。U4有1个种子的pinv_lo矩阵截幅（跨三档复用），不利结果全部保留；无截幅理想伪逆尚未检验。

## 待决定清单

- 若开展下一轮，是否采用“零额外校准/矩阵反馈，但保留每样本范数bit”的另一种shift定义？本轮已按总数字反馈为0完成，不需要该决定才能解释当前结果。
- 是否另立预注册任务，用更宽或自适应量化范围检验无截幅pinv_lo？本轮宽谱证伪线已触发，未扩范围重跑，当前结果不能回答理想无截幅版本。

这些是未来实验设计选择；本轮交付无阻塞事项。冻结与只读完整性、结果回核和进程回收见[FINAL_CHECK.json](FINAL_CHECK.json)、[RECLAMATION.json](RECLAMATION.json)。
'''
(R/'VERDICT.md').write_text(verdict)
print(json.dumps({'training_rows':{v:len(rr) for v,rr in raws.items()},'budget_rows':len(ledger),'reports_written':True}))
