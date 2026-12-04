# -*- coding: utf-8 -*-

import json, csv, hashlib, datetime, os, signal

from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]

def read(p):
    return json.loads((R / p).read_text())

p = read('results/primary.json')

cs = read('results/correlations.json') if (R / 'results/correlations.json').exists() else []

gate = read('results/precheck.json')

completion = read('results/completion.json')

events = read('results/stop_events.json')

audit = read('results/verification_final.json')

assert completion['finished'] and audit['all_passed']

with (R / 'results/main_summary.csv').open('w') as f:
    w = csv.writer(f)
    w.writerow(['Nr', 'angle', 'method', 'accuracy', 'accuracy_ci_low', 'accuracy_ci_high', 'ce', 'ce_ci_low', 'ce_ci_high'])
    for cell in p:
        for (method, s) in cell['summary'].items():
            w.writerow([cell['n'], cell['angle'], method, s['accuracy']['mean'], *s['accuracy']['ci95'], s['ce']['mean'], *s['ce']['ci95']])

with (R / 'results/correlation_summary.csv').open('w') as f:
    w = csv.writer(f)
    w.writerow(['Nr', 'angle', 'candidates', 'seeds', 'rho_mean_accuracy', 'rho_seed_min', 'rho_seed_max', 'bootstrap_low', 'bootstrap_high'])
    for c in cs:
        w.writerow([c['n'], c['angle'], c['candidate_count'], c['seed_count'], c['spearman'], min(c['per_seed_rhos']), max(c['per_seed_rhos']), *c['descriptive_seed_bootstrap_ci95']])

with (R / 'results/by_seed.csv').open('w') as f:
    rows = [json.loads(s) for s in (R / 'results/formal_raw.jsonl').read_text().splitlines()]
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

def status(line, key, ss):
    if any((e['line'] == line and e['action'] == 'falsified_stop' for e in events)):
        return '指定证伪线触发（限本轮冻结模型）'
    if len(ss) == 6 and all((x[key] for x in ss)):
        return '本轮六格完整数值条件满足；非普遍定理'
    if len(ss) < 6:
        return '未完成全部条件，不能完整判定'
    return '完整数值条件未满足，亦未触及指定证伪线'

statuses = [
    status('G42.1', 'G421_supported', p),
    status('G42.2', 'G422_supported', p),
    status('G42.3', 'supported', cs),
]

accs = [x['summary']['S_LAP']['accuracy']['mean'] for x in p]

gains = [x['CE_gain']['mean'] for x in p]

gaps = [x['CE_gap']['mean'] for x in p]

rhos = [x['spearman'] for x in cs]

fmt = lambda x: f'{x:.8f}'

lines = [
    '# G42 判定',
    '',
    f"原定位移 **d={gate['selected_d']}λ** 六格预检通过；未调整任务、位移或正式网格。正式统计单位为 **8 个新独立种子**。以下判定仅限已冻结的各向同性联合高斯几何分类模型，不能升级为端到端最优解定理。",
    '',
    '| 命题 | 判定 | 关键数字 | 证据路径 |',
    '|---|---|---|---|',
    f'| G42.1 线性分配最优置换有效性 | **{statuses[0]}** | LAP准确率 {min(accs) * 100:.4f}%–{max(accs) * 100:.4f}%；CE优势 {min(gains):.6f}–{max(gains):.6f} | [逐格主结果](results/primary.json)、[逐种子](results/by_seed.csv) |',
    f'| G42.2 逼近polar_64 | **{statuses[1]}** | CE(LAP)−CE(polar_64) {min(gaps):.6f}–{max(gaps):.6f}；逐格配对95%CI见下表 | [逐格主结果](results/primary.json)、[停止记录](results/stop_events.json) |',
    f'| G42.3 得分与准确率强相关 | **{statuses[2]}** | 全候选Spearman {min(rhos):.6f}–{max(rhos):.6f}，{len(cs)}格完成 | [全集相关](results/correlations.json)、[候选及逐种子模型](results/) |',
    '',
    '## 正式五臂结果',
    '',
    '准确率为8种子均值；CE为自然对数交叉熵。每臂同3840训练例、120步及8192测试例。',
    '',
    '| 阵列/角度 | S0 acc / CE | LAP acc / CE | heuristic acc / CE | polar_64 acc / CE | CSI acc / CE |',
    '|---|---|---|---|---|---|',
]

for x in p:
    vals = [f"{x['summary'][m]['accuracy']['mean'] * 100:.4f}% / {x['summary'][m]['ce']['mean']:.6f}" for m in ['S0', 'S_LAP', 'S_heuristic', 'polar_64', 'CSI']]
    lines.append(f"| {x['n']} / {x['angle']}° | " + ' | '.join(vals) + ' |')

lines += [
    '',
    '| 阵列/角度 | CE(S0)−CE(LAP) | CE(LAP)−CE(polar) | 后者配对95%CI |',
    '|---|---|---|---|',
]

for x in p:
    lines.append(f"| {x['n']} / {x['angle']}° | {x['CE_gain']['mean']:.8f} | {x['CE_gap']['mean']:.8f} | [{x['CE_gap']['ci95'][0]:.8f}, {x['CE_gap']['ci95'][1]:.8f}] |")

lines += [
    '',
    '## 全部置换的端到端相关',
    '',
    '| 阵列/角度 | 候选数×种子数 | 主Spearman | 单种子Spearman范围 | 描述性种子bootstrap 95%CI |',
    '|---|---|---|---|---|',
]

for c in cs:
    lines.append(f"| {c['n']} / {c['angle']}° | {c['candidate_count']:,}×8 | {c['spearman']:.8f} | {min(c['per_seed_rhos']):.6f}–{max(c['per_seed_rhos']):.6f} | [{c['descriptive_seed_bootstrap_ci95'][0]:.6f}, {c['descriptive_seed_bootstrap_ci95'][1]:.6f}] |")

objective_accuracy = [
]

for c in cs:
    dest = R / f"results/n{c['n']}_a{c['angle']}"
    sel = json.loads((dest / 'selection.json').read_text())
    a = np.load(dest / 'exhaustive/aggregate.npz')
    acc = a['mean_accuracy']
    i = sel['LAP']
    j = int(np.argmax(acc))
    objective_accuracy.append(dict(n=c['n'], angle=c['angle'], LAP_index=i, LAP_mean_accuracy=float(acc[i]), sample_best_index=j, sample_best_mean_accuracy=float(acc[j]), sample_best_minus_LAP=float(acc[j] - acc[i]), candidates_strictly_more_accurate=int(np.count_nonzero(acc > acc[i])), LAP_score=float(a['scores'][i]), sample_best_score=float(a['scores'][j]), selection_bias_warning='Descriptive in-sample candidate maximum, not a confirmed expected-accuracy advantage'))

(R / 'results/objective_vs_accuracy.json').write_text(json.dumps(objective_accuracy, indent=2))

lines += [
    '',
    '得分最优不等于样本内准确率排名第一。以下只是已完成全集的描述性回读，未另加训练或选择确认样本，不能据此证明某候选的真实期望准确率优于LAP。',
    '',
    '| 阵列/角度 | 样本准确率高于LAP的候选数 | 全集样本最高准确率−LAP（百分点） |',
    '|---|---|---|',
]

for x in objective_accuracy:
    lines.append(f"| {x['n']} / {x['angle']}° | {x['candidates_strictly_more_accurate']} | {x['sample_best_minus_LAP'] * 100:.6f} |")

total = sum((c['candidate_count'] * c['seed_count'] for c in cs))

lines += [
    '',
    f'完整训练并测试 **{total:,} 个候选/种子模型**。每个候选都从共同初值独立训练，不是复用一个分类器做一次前向，也不是只枚举几何得分或抽样置换。主相关为“几何得分 vs 各候选8种子平均准确率”；它不等于要求每个种子的相关都≥0.85。分数按12位小数合并浮点伪并列，准确率使用精确计数平均。单种子范围全部披露。描述性相关区间用256次种子重采样，不把候选当独立实验重复；CE差区间为20000次配对种子bootstrap。',
    '',
    '每格 `results/n{Nr}_a{角度}/assignments.npz` 保存全部置换与精确分数；`exhaustive/seed_{seed}.npz` 保存每候选末参数、CE、accuracy；`exhaustive/aggregate.npz` 保存8种子准确率矩阵、平均CE/accuracy与得分；完整分块原始结果另留。`world_{seed}.npz` 保存训练、测试及导频随机场，可直接独立复算。',
    '',
    '## 预检、数学结论与限制',
    '',
    '| 阵列/角度 | 预检S0准确率 | 预检CSI准确率 |',
    '|---|---|---|',
]

for x in gate['attempts'][-1]['cells']:
    lines.append(f"| {x['n']} / {x['angle']}° | {x['summary']['S0']['accuracy']['mean'] * 100:.6f}% | {x['summary']['CSI']['accuracy']['mean'] * 100:.6f}% |")

lines += [
    '',
    '预检使用842100000–842100007，正式使用842200000–842200007；随机流按SeedSequence([seed,Nr,stream])隔离。门槛按八种子均值，而非要求每个种子均过门槛；失败或不利单种子未删除。原预检备选位移.5/.6因首点通过而未运行。见 [预检原始结果](results/precheck_raw.jsonl)、[SPEC](SPEC.md)、[预检冻结](freeze_precheck.json)、[正式冻结](freeze_formal.json)。',
    '',
    '可以严格推出的是 **LAP最大化指定线性迹得分**：Re tr(C00 AᴴΠ)=Re tr(C10ᴴΠ)=Σᵢ Re C10[perm(i),i]。Hungarian与全枚举核对。训练准确率还依赖与前向信道相关的δ、梯度噪声、非凸优化及有限样本；本轮数值不能证明LAP在所有置换中端到端准确率最高。详见 [数学说明](MATH.md)。',
    '',
    'polar_64是Ahat的酉极因子，不是分类CE的严格上界；同一加权迹在所有酉矩阵上的理论最优由C10的极因子给出，二者一般不同。CSI同样是理想梯度参照，不是非凸优化的严格准确率上界。',
    '',
    '零反馈限定为训练期间零数字反馈、零校准导频；仍发送物理回程梯度。LAP使用已知精确阵列、位移长度、三个精确运动角及精确各向同性谱。没有把粗角误差、未知角谱或先验获取成本隐藏为已验证内容。',
    '',
    '## 成本与核验',
    '',
    '| 阵元数 | S0/LAP/heuristic RF / 数字bit | polar RF / 数字bit | CSI特权 |',
    '|---|---|---|---|',
]

for n in [7, 9]:
    lines.append(f'| {n} | 7680 / 0 | {7680 + 64 * (2 + n)} / {64 * 4 * n * 16 + 2 * n * n * 16} | 精确瞬时F；如以每例2导频获取，则11520 RF，另需数字梯度反馈 |')

lines += [
    '',
    '所有物理臂统一公开L=8√Nr归一化，无逐样本范数反馈；同训练样本比较，不是同总RF预算。离线枚举候选的计算量未冒充实际部署导频开销。',
    '',
    f"初始复梯度有限差分最大误差为{max((x['gradient_max_abs'] for x in read('results/verification_initial.json').values())):.3g}；独立标量训练与向量化训练最大末参数误差{max((x['scalar_vs_vector_max'] for x in read('results/verification_initial.json').values())):.3g}。最终核验独立重算全部{audit['main_models_independently_retested']}个主臂模型测试指标，最大差{audit['independent_test_max_error']:.3g}；全集检查每候选每种子恰出现一次、分块与整种子结果逐值一致、功率与有限性、主臂与全集相同置换参数一致、秩相关独立重算；每格每种子另取固定的S0/LAP/heuristic/中位索引/末索引模型独立重算测试。未声称对全部数百万模型重复做独立测试前向。见 [初始核验](results/verification_initial.json)、[最终核验](results/verification_final.json)。",
    '',
    '首次串行计算在进入9阵元全集后，依据实际吞吐发现完整枚举可能超过原资源上限；以SIGTERM受控停止，日志/退出码和已完成检查点全部保留。恢复前冻结8个独立种子的CPU并行调度，原数值内核SHA256保持不变，未改算法或统计终点。完整检查点复用，中断文件如有则保留后按同一内核精确重算；不挑选重复运行结果。随后又冻结双精度等价收缩优化：8种输入模式精确复用、batched matmul替代同一收缩。固定诊断种子两阵列各128候选的新旧准确率完全一致，末参数最大差9.77e-15、CE最大差2.11e-15；该交接的旧进程日志同样保留。见 [优化补充](ACCELERATION_REVISION.md)、[数值等价核验](results/verification_fast_backend.json)、[第二次交接](logs/acceleration_handoff.json)。原4小时正式阶段上限未延长。见 [调度补充](ORCHESTRATION_REVISION.md)、[调度冻结](freeze_orchestration.json)、[交接记录](logs/orchestration_handoff.json)、[原退出码](logs/formal_exit.json)、[并行交接退出码](logs/parallel_exit.json)、[最终退出码](logs/accelerated_exit.json)。',
    '',
    '报告首轮在命令行执行时出现Non-UTF-8读取错误，脚本整体UTF-8解码成功，底层原因未定位。保留原脚本和失败日志后，仅给报告脚本声明UTF-8并将长列表格式化为多行；数值结果和已通过的独立核验未变更。见 [报告修订记录](logs/report_revision.json)、[首轮失败](logs/report.log)、[修订脚本](src/report_v2.py)。所有停止事件见 `results/stop_events.json`；没有为救结论新增角度、位移、种子、方法或训练轮数。只读源哈希前后相同；未访问skill、禁用目录、其他会话或模型。回收记录见 [RECLAMATION.json](RECLAMATION.json)，访问记录见 [SESSION_START.md](SESSION_START.md)。',
    '',
    '## 未明确事项与本轮实施口径',
    '',
    '1. 任务书没有指定分类输入/标签、角谱、完整学习器、导频估计器、回程归一化和比较预算。本轮沿用资料中的三维独立±1输入、标签1[x0*x1>0]、几何相关无线信道二分类；各训练例独立重采样双时刻信道。统一物理臂归一化与训练样本。若原意为直接分类位置或形状，则本轮未检验该标签任务；也未检验任意未知散射谱或连续移动轨迹。',
    '2. “粗运动角先验”未给误差分布，本轮将15°/37°/73°视为已知精确值，位移也已知。误差鲁棒性未检验。',
    '3. “全部候选”的端到端评估成本巨大，本轮按Nr!完整全集实施。主Spearman按候选8种子平均准确率，单种子值另报；若原意为每个单种子均≥0.85，必须按单种子表重新解读，不能将平均结论偷换为逐种子保证。',
    '4. G42.2将“CE差距”实施为有符号mean[CE(LAP)−CE(polar_64)]，与原证伪线“恶化”一致；逐格原始数字允许核对绝对差。',
    '5. LAP的零反馈选择不等于免费获得所有统计先验；精确几何先验共享成本未计。数学上的得分最优不等于端到端准确率最优。',
    '6. 预检须在SPEC之前计算与先冻结再计算存在字面时序冲突；本轮先冻结预检协议，预检通过后冻结最终SPEC，正式计算最后启动。',
    '',
    '## 由本轮结果引出的后续命题（未运行）',
    '',
    '1. **粗角误差下有效性**：固定本轮阵列、任务和新8种子，仅用真实角±10°的错误先验构造LAP，所有六格仍达到平均准确率≥92%、相对S0的CE优势≥0.30。证伪线：任一格准确率<85%或CE优势<0.15。',
    '2. **同归一化下跨角谱迁移**：固定本轮训练协议，真实角谱改为70%集中在35°、κ=2的von Mises簇加30%各向同性，而LAP仍只按各向同性几何选择；所有六格相对polar_64平均CE恶化≤0.02。证伪线：任一格恶化>0.03且配对95%CI下界>0。',
    '3. **得分最优与准确率最优的分离**：在相同协议的新8种子上，LAP的八种子平均准确率与全候选最大平均准确率相差≤0.5个百分点。证伪线：任一格差值>0.5个百分点；必须再用独立确认种子评价被选的准确率冠军，避免把全集选择偏差当真实优势。',
    '',
]

(R / 'VERDICT.md').write_text('\n'.join(lines))

print('\n'.join(statuses))
