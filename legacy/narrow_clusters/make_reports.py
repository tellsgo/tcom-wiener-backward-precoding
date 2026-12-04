import pathlib,json
R=pathlib.Path(__file__).resolve().parent
P=json.loads((R/'PRIMARY_RESULTS.json').read_text())
def st(x):return f"{x['mean']:.8g}，95% CI [{x['ci95'][0]:.8g}, {x['ci95'][1]:.8g}]，正差种子{x['positive_seeds']}/8"
(R/'V0/REPORT.md').write_text('# V0\n\n16格全部通过预设0.05误差线；最大误差0.0056588（表中舍入数）/0.0056545（256条原始记录）。无符号错误。训练准入通过。\n\n全部数字见results/comparison.csv、results/results.json；全种子核对见results/record_audit.json。迹比定义误差在浮点舍入内，但完整C00/C10存在空间相位差，见矩阵差与scalar_operator_miss列。两个失败尝试均保留。\n')
for v in ['V1','V2','V3','V5']:
 s=json.loads((R/v/'results/summary.json').read_text());lines=[f'# {v}', '', '全部冻结设置如下；表中为8独立种子均值，各位移并非独立重复。主统计见run根PRIMARY_RESULTS.json。', '', '| 设置 | 方法 | CE | 准确率 |', '|---|---|---:|---:|']
 for k,c in s.items():
  for m,x in c['arms'].items():lines.append(f"| {k} | {m} | {x['ce']:.6f} | {100*x['accuracy']:.3f}% |")
 if v=='V1':lines+=['','主终点raw−phase CE：'+st(P['H2']['primary'])+'。四个合资格格全部保留。','窄谱幅度范围/相位及Doppler均值逐行保存于geometry字段；CSI为RF预算对照。']
 if v=='V2':lines+=['','主终点Doppler−phase CE：'+st(P['V2']['doppler_minus_phase'])+'。没有触发所有位移等效的降级线。']
 if v=='V3':
  lines+=['','| 任务 | phase版本−scalar | 配对CE差/95%区间 | 0.02非劣 |','|---|---|---|---|']
  for task,methods in P['H3'].items():
   for m,x in methods.items():lines.append(f"| {task} | {m} | {st(x)} | {x['noninferior']} |")
  lines+=['','消息逐格结果见results/message_summary.json，完整144条训练参数/BLER/预算见message_runs.json。连续phase与scalar平均BLER均2.0950%；2bit为2.3010%；1bit为2.6586%；CSI为1.6571%。','连续phase差异由Adam尺度抵消解释。1bit在几何任务已触发显著劣于标量的证伪线，没有继续调相位码本。2bit满足预设非劣界，但消息CE仍比标量高0.00872，不能称完全等效。范数量化截断见DEVIATIONS.md和INTEGRITY.json。']
 if v=='V5':lines+=['','主终点第一负瓣−第二正瓣raw CE：'+st(P['H5']['negative_minus_positive_raw_ce'])+'。','J0零点：'+str(P['H5']['zeros_lambda'])+'；网格rho与J0最大差2.37e−16。主内部点第二正瓣平均准确率94.05%，第一负瓣41.63%。靠近零点的弱幅度/估计不稳未被隐藏，0.9与1.35λ不保证达到CSI。']
 lines+=['','全部方法的原始轨迹、初末参数、估计校准量、预算和失败记录均保留。定义和停止规则见SPEC.md，运行日志、退出和主机信息见results/phase-*及RECLAMATION.md。']
 (R/v/'REPORT.md').write_text('\n'.join(lines)+'\n')
lines=['# V4','', '原单时隙任务的四种编码器，8种子，每种子8192个前向样本；完整固定网格及纯相位校验见results/all_runs.json。', '', '| 编码器 | 平均真样本梯度范数平方 | 边界误差>0.02λ数 | 最大有限差分误差 |', '|---|---:|---:|---:|']
for k,x in P['H4'].items():lines.append(f"| {k} | {x['mean_true_gradient_squared']:.7g} | {x['errors_over_002']}/{len(x['boundary_errors'])}可比较 | {x['fd_max']:.3g} |")
lines+=['','实线性相位偏移最大绝对值0.110°，小于预设5°，没有稳定偏移。归一化两组的总体编码器损失因发送列旋转对称性而平坦，表中小梯度是有限样本梯度，不能当总体学习信号。其边界偏差数值上触发预设线，诊断后判为测试退化，不据此声称H4整体已经证伪。','标量注入恒等式在所有组残差<1.28e−13；确定性c=1+i实参例边界135°，支持有条件的可构造性。H4实际几何偏移结论证据不足；实参数/非全纯本身不是充分条件。没有重新挑seed、换任务或追加扫参。','推导与退化原因见run根TEACHING_ANCHOR.md；不利记录全部保留。']
(R/'V4/REPORT.md').write_text('\n'.join(lines)+'\n')
(R/'V6/REPORT.md').write_text('# V6\n\n详细阅读范围、出处、页码、未获得全文及新颖性判断见run根V6_LITERATURE.md。原文PDF、文本提取、页面目检图、搜索返回及访问失败在results/。未声称阅读全文。1991原文的90°条件已核实；最早来源需Morgan 1980全文，Elliott 2001相关章节仍缺。\n')
(R/'README.md').write_text('# 本次检验入口\n\n先读VERDICT.md，再按证据路径查看。所有实验阈值见V0–V6/SPEC.md；主统计在PRIMARY_RESULTS.json；1176条训练的预算在BUDGET_LEDGER.csv；图figures/evidence.png/pdf仅为8种子均值，置信区间见主统计。输入122文件hash未变，6个gtask任务exit=0且PID/会话消失，见FINAL_CHECKS.json、RECLAMATION.json。\n\n不直接覆盖重跑：复制整个run到新runs目录，改唯一任务名、重新冻结，使用infra/gtask.py启动shared/src/experiment.py V1/V2/V3/V5、V3/src/message.py和V4/src/probe.py。共享模块是从input复制而来，输入不参与写入。V0代码和V6下载/提取失败均保留。分析脚本analyze.py，报告脚本make_reports.py，回收脚本closeout.py；原命令在各job.json。\n')
