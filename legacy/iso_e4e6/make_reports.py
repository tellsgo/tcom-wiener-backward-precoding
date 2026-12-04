from pathlib import Path
import json,csv,datetime,hashlib
R=Path(__file__).resolve().parent
load=lambda p:json.loads((R/p).read_text())
p4=load('E4/results/primary.json');p6=load('E6/results/primary.json');p5=load('E5/results/primary.json');p=p4['spatial']['polar'];a=p5['M4_Adam'];b=p5['by_spectrum']
def fmt(s):return f"{s['mean']:+.6f} [{s['ci95'][0]:+.6f}, {s['ci95'][1]:+.6f}]"
def save(p,t):(R/p).write_text(t)
verdict=f'''# 第三轮：空间矩阵校正的独立检验

Run `20261015_073456`。按 E4 → E6 → E5 完成；2016条唯一训练记录（1008评估、1008调参）。E4/E5共享8个新独立种子，E6另8个评估种子，SGD另3个调参种子；没有调用其他会话或模型。下述判定仅限冻结模型、截断、量化及有限预算。

| 命题 | 判定 | 关键数字与证据路径 |
|---|---|---|
| M1 空间信息消除近零下降 | **在本设定下成立，按预设差距减半标准** | 主方法polar_oracle近零−参照CE **{fmt(p['M1_gap'])}**，上界远小于0.126；相对本轮scalar_oracle的配对差距减少{fmt(p['paired_gap_reduction'])}。见 [E4主统计](E4/results/primary.json)、[原始记录](E4/results/all_runs.json)。 |
| M2 可部署空间校正优于标量 | **在本设定下成立** | 近零phase_64−polar_64 CE **{fmt(p['M2_improvement'])}**，8/8种子改善；支付相同64对导频及额外288bit矩阵分享。见 [E4主统计](E4/results/primary.json)、[逐行预算](BUDGET_LEDGER.csv)。 |
| M3 不必额外等待 | **在本设定下通过0.02非劣界** | 直接polar_64近零CE−d1 phase_64 **{fmt(p['M3_difference'])}**，上界<0.02；避免额外1.084–1.312ms等待（3.5GHz、15m/s示例）。见 [E4主统计](E4/results/primary.json)、[延迟账](E4/results/DELAYS.csv)。 |
| M4 酉因子优于伪逆 | **部分支持；原强表述证据不足，未触发反向劣化证伪线** | 大范数组pinv−polar：SGD **{fmt(p6['groups']['large'])}**，Adam **{fmt(a['groups']['large'])}**。两优化器各16格均通过点态0.02非劣界；SGD通过事前“大组改善≥0.02且CI>0”标准，Adam仅小幅显著改善，未达到该幅度；严格每格不差未证明。见 [E6统计](E6/results/primary.json)、[Adam比较](E5/results/M4_ADAM_COMPARISONS.csv)、[图](figures/E6_evidence.png)。 |
| M5 远离零点的空间增益 | **开放结果：未见稳定总体增益；宽谱pinv有小幅退步** | phase−polar：宽谱 **{fmt(b['broad']['phase_64-minus-polar_64'])}**，窄谱 **{fmt(b['k50']['phase_64-minus-polar_64'])}**，均跨0；phase−pinv宽谱 **{fmt(b['broad']['phase_64-minus-pinv_64'])}**、窄谱 **{fmt(b['k50']['phase_64-minus-pinv_64'])}**。见 [逐格及逐谱配对表](E5/results/PAIRED_COMPARISONS.csv)、[E5统计](E5/results/primary.json)。 |

主终点事前选polar，未按结果换成pinv。次要pinv同样通过M1–M3：oracle gap {fmt(p4['spatial']['pinv']['M1_gap'])}；近零改善{fmt(p4['spatial']['pinv']['M2_improvement'])}；相对等待差{fmt(p4['spatial']['pinv']['M3_difference'])}。主结果不依赖事后挑选空间方法。

**解释限度。** 本轮scalar oracle近零−参照为{fmt(p4['gaps']['scalar_oracle'])}；历史+0.252442只用于预设0.126阈值，本轮没有伪造跨轮种子配对。空间oracle的gap接近0，支持消除这里可见的标量近零惩罚；不意味着所有任务和空间统计都可恢复。M3仅证明固定训练预算下的CE非劣，不证明异步系统墙钟更快。

M4的“明显更好”在计算前操作化为“大组平均改善≥0.02且区间下界>0”，这是本轮附加明确的幅度要求；若只指统计显著，大组在Adam与SGD下都为正，但Adam仅改善0.002381。没有证据把该微小优势写成统一的大性能收益。SGD三方法均从固定七点网格选中全几何共用学习率0.3。两优化器的评估种子不相同，不能把两个改善均值直接当配对优化器因果效应。

大组由精确、**已经相对0.1截断**的pinv M谱范数>2定义：broad d=.3/.4/.5与k50 d=.3；其余12格小组。近零三点均截断至秩2，||M||约1.01–1.02；未经截断的范数约18–229不用于本轮训练。不能据此声称已检验近零无截断的爆炸伪逆。k50 .4/.5也因相对截断落入小组，分组非按位移单调。

**预算。** phase_64为64对、8000RF、73728bit；矩阵64为64对、8000RF、74016bit。oracle固定3840例、7680RF、61440bit，精确A/M为免费特权信息；CSI2666例、7998RF、170624bit。polar_64实际传16bit×18元素，再本地重投影为酉矩阵；并非免费共享精确矩阵。所有成本与等待分别列于 [BUDGET_LEDGER.csv](BUDGET_LEDGER.csv)。

**公式修正。** 任务书若写Aᴴ=WP，则AᴴWᴴ=WPWᴴ，通常不等于P。按指定M=Wᴴ实现后仍得到半正定左因子；没有换成另一种校正。公式、假设与可能误用见 [TEACHING_ANCHOR.md](TEACHING_ANCHOR.md)。

**统计与完整性。** 所有区间为20000次配对种子bootstrap双侧95%百分位区间，先在种子内平均位移；各格区间是点态区间，不声称同时覆盖全部几何或多终点家族显著性。[INTEGRITY.json](INTEGRITY.json)确认82项统计独立重算一致、405个只读文件及文件清单未变、冻结SPEC/源码未变、2016条网格记录完整、预算与功率通过。矩阵/导频/范数量化截幅均为0。三个托管任务退出0，专属会话和工作负载PID均已结束；见 [RECLAMATION.json](RECLAMATION.json)。本轮无失败训练，无扩网格，无删不利种子，无归档。未访问任何skill文件。

## 待决定清单

- M4最终表述是否采用“0.02界内非劣；SGD大组有实质优势、Adam优势小”，而非“各几何严格不差且均明显更好”。本轮保留原强命题为证据不足，不替用户改结论。
- 若要判断实际部署收益，是否另立含控制链路速率、矩阵更新频率、真实连续运动、异步梯度陈旧及吞吐的任务。本轮仅分别记288bit成本和信道年龄，不把它们自动折算为净墙钟收益。
- 若需要推广至无截断伪逆、其他奇异值阈值或其他范数分组，应另立预注册任务；本轮不移动阈值或补扫参数救结论。

完整冻结规程见 [E4](E4/SPEC.md)、[E6](E6/SPEC.md)、[E5](E5/SPEC.md)；图和可重建数据在 [figures/](figures/)，所有适配见 [DEVIATIONS.md](DEVIATIONS.md)。
'''
save('VERDICT.md',verdict)
report='# E4：近零空间校正\n\n288条评估完整。主polar、次pinv事前冻结；8个新独立种子。\n\n|方法|M1近零−参照|M2 phase−空间|M3空间−等待|\n|---|---|---|---|\n'
for k,q in p4['spatial'].items():report+=f"|{k}|{fmt(q['M1_gap'])}|{fmt(q['M2_improvement'])}|{fmt(q['M3_difference'])}|\n"
report+='\n两种方法均通过三条线；主判定只用polar。M1使用oracle，其余使用付费64导频版本。\n\n逐格CE和accuracy见 results/SUMMARY.csv；每种子校准/范数/误差见 results/RAW_METRICS.csv；全训练轨迹、参数、预算见 results/all_runs.json；源码与SPEC冻结见 freeze_manifest.json。原始结果包含不利种子，未剔除。\n\n证据图：[E4](../figures/E4_evidence.png)。完整预算见 ../BUDGET_LEDGER.csv；等待对照多1.084–1.312ms，不模拟异步陈旧。回收见 RECLAMATION.md。\n'
save('E4/REPORT.md',report)
report='# E6：SGD伪逆与极分解\n\n固定七点网格×3调参种子×16几何×3方法，共1008条调参；8个不交评估种子，共384条评估。所有方法选中全几何共享学习率0.3，未扩网格。完整网格见 results/LR_GRID.csv 与 tuning_all_runs.json。\n\n正差=pinv−polar，正值表示polar更好。\n\n|组|SGD差及95%CI|Adam差及95%CI|\n|---|---|---|\n'
for k in ['large','small']:report+=f"|{k}|{fmt(p6['groups'][k])}|{fmt(a['groups'][k])}|\n"
report+='\nSGD大组通过预设改善幅度0.02与CI>0；两组及每格均满足0.02非劣界。严格每格“绝不差”未证明：例如isotropic .38的均值略负且CI含0。Adam大组虽显著为正，幅度仅0.002381，故M4跨优化器的强表述证据不足。\n\n|几何|SGD pinv−polar|\n|---|---|\n'
for name,s in p6['per_geometry'].items():report+=f'|{name}|{fmt(s)}|\n'
report+='\n分组基于精确截断后的pinv谱范数，而非估计范数或训练表现。大组包含broad .3/.4/.5与k50 .3。预检 results/preflight.json含全部精确范数与未截断范数。每种子估计范数另见 results/RAW_METRICS.csv。全部图：[E6](../figures/E6_evidence.png)。不同优化器使用不交评估种子；不声称已作配对优化器交互效应检验。\n\n无证伪后追加探索；未扩参数；回收见 RECLAMATION.md。\n'
save('E6/REPORT.md',report)
report='# E5：远离零点的开放结果\n\n10格×4方法×8种子共320条；另按冻结规程补d1两矩阵臂×8种子16条，形成Adam完整16格M4证据，总336条。E4/E5共享8个新种子，不冒充16独立样本。\n\n正phase−spatial表示空间改善。\n\n|谱或格|phase−pinv|phase−polar|\n|---|---|---|\n'
for name,cc in dict(p5['by_spectrum'],**p5['per_geometry']).items():report+=f"|{name}|{fmt(cc['phase_64-minus-pinv_64'])}|{fmt(cc['phase_64-minus-polar_64'])}|\n"
report+='\n宽谱pinv平均小幅劣于标量；polar在宽谱和窄谱的平均改善区间均含0。不将个别有利格当整体优势，也不将跨0当完全相等。逐种子配对值、所有方法CE、accuracy见 results/PAIRED_COMPARISONS.csv、SUMMARY.csv、RAW_METRICS.csv。M4 Adam证据在 results/M4_ADAM_COMPARISONS.csv，计入E4五格和d1补充，不计重复样本。回收见 RECLAMATION.md。\n'
save('E5/REPORT.md',report)
anchor=r'''# 教学锚点：右乘校正消掉的是旋转，还是所有可辨识幅度？

关键代码：[round3.py:23](shared/src/round3.py:23) 构造M；[learning_core.py:228](shared/src/learning_core.py:228)实际先乘M再归一化发回；[run_learning.py:45](shared/src/run_learning.py:45)是沿用的矩阵校准估计。

设 B=Aᴴ=UΣVᴴ。条件联合高斯模型给出 E[H_r|H_f]=A H_f，接收端种子δ依赖本次前向及前向噪声，而回程创新在给定H_f时独立。忽略量化误差后的条件均值回程为

\[
E[g_{\rm back}\mid H_f,\delta]=H_f^H B M\delta,
\quad
\begin{cases}
M_{\rm pinv}=V\Sigma_\tau^+U^H, & BM_{\rm pinv}=U\operatorname{diag}(\mathbf1_{\sigma_i>0.1\sigma_{\max}})U^H,\\
M_{\rm polar}=VU^H, & BM_{\rm polar}=U\Sigma U^H=(A^H A)^{1/2}\succeq0.
\end{cases}
\]

pinv在保留子空间恢复单位幅度，但放弃弱模态；polar保留模态幅度，去除酉旋转，||M||₂=1。ρ=tr(C10)/tr(C00)接近0只表示一个迹平均发生抵消，不表示B各模态没有信息，这正是M1/M2成立所利用的空间结构。

**任务书里的乘法次序。** 若用右极分解B=WP，W=UVᴴ、P=VΣVᴴ，则B Wᴴ=WPWᴴ=UΣUᴴ，通常≠P。不能把酉因子与P交换。本轮按指定M=Wᴴ实现，没有换成左侧后处理；预检用非正规随机复矩阵验证“左正因子正确、右正因子一般不等”，并与numpy.pinv(rcond=.1)对照。证据见各实验 results/preflight.json。

**物理功率与噪声。** 实际发送 t=Mδ/||Mδ||，用16bit量化范数q恢复规模，因此单次回程为 q H_rᴴt+q n_b。大的M并不通过更大发射功率获益，而可能放大恢复后的反向接收噪声及改变更新尺度。公共量化上界也按||M||₂变化。代码在 learning_core.py:215–234；账本与功率审计确认没有隐形增大发射功率。

**估计与编解码。** Ahat来自64对有噪声、量化导频，含.02 ridge及.02协方差下限；不是精确A。pinv与polar从同一Ahat构造。polar发送18个16bit实数后，双方对解码矩阵做最近酉重投影（V/SVD确定性运算），因此实际M保持酉性；它对精确A的条件均值未必仍严格半正定。oracle是唯一可直接使用真实A且免去矩阵量化的诊断臂。

**最容易过度解释的三处。**

1. 半正定的BM不是训练CE排序定理：H_f、接收机、投影、噪声和优化器共同影响有限预算学习。M4在Adam只有小优势，在SGD更大。
2. 本轮pinv是相对阈值0.1的截断伪逆。近零几何秩2，范数约1，而无截断逆范数可达229；没有测试那个爆炸版本。分组阈值2用同一个截断矩阵计算，不能混用未经截断范数。
3. 小谱协方差可能病态，估计的协方差下限会改变Ahat；窄谱空间校正未显出稳定收益。不能从oracle结果推出有限导频在所有谱上有收益。

本轮可以支持的是：在所测3端口XOR同步训练与预算下，空间校正跨过标量迹相关的近零惩罚，且无需追加运动等待。它不是对所有信道、模型、精度或优化器的普遍保证。
'''
save('TEACHING_ANCHOR.md',anchor)
with (R/'DEVIATIONS.md').open('a') as f:f.write('''
## 完成后核对

- 无失败训练、无结果驱动代码改动；所有SPEC和训练源码哈希保持冻结。分析/绘图/报告脚本在训练后生成，不参与方法或参数选择。
- M4“明显更好”的幅度在SPEC预先取0.02（任务书只明确给出反向劣化0.02证伪线）；因此Adam大组虽统计显著仍记强表述证据不足。原数值完整提供，不隐瞒对“明显”的操作化影响。
- 不读取或加载任何SKILL.md；所有读取的规约见SESSION_START.md。原始与前两轮405个普通文件及路径集合未变。
- 本机墙钟日期为2026-10-15（UTC+08），run ID采用本机开始时刻；托管任务运行时钟与冻结记录均保留。
- 两张证据图已实际打开检查，无标题/图例/误差棒遮挡；图中文字用英文以避免机器中文字体依赖，报告均为中文。
''')
save('README.md','''# 本轮交付入口

- 结论与待决定：[VERDICT.md](VERDICT.md)
- 公式与边界：[TEACHING_ANCHOR.md](TEACHING_ANCHOR.md)
- 逐行成本：[BUDGET_LEDGER.csv](BUDGET_LEDGER.csv)
- 原始结果：E4/E6/E5 的 results/all_runs.json；调参：E6/results/tuning_all_runs.json。
- 每实验含SPEC、src入口、SOURCE_MAP、冻结哈希、原始数据、日志、REPORT、RECLAMATION；全部依赖源码在本run/shared/src，无外部运行依赖。
- 核验：[INTEGRITY.json](INTEGRITY.json)、[RECLAMATION.json](RECLAMATION.json)
- 可重建图：figures/plot_evidence.py、E4_data.csv、E6_data.csv，以及PNG/PDF。

从已有原始行重建统计与图（不再训练）：`PYTHONDONTWRITEBYTECODE=1 python3 analyze.py`，`PYTHONDONTWRITEBYTECODE=1 python3 figures/plot_evidence.py`。训练入口E4/E6/E5/src/launch.py；若重跑应复制为新的run并保留当前结果，勿覆盖本冻结证据。
''')
with (R/'SESSION_START.md').open('a') as f:f.write('\n## 完成记录\n\n- 完成时间：'+datetime.datetime.now().astimezone().isoformat()+'。\n- 未访问任何skill文件；未调用其他模型/会话。输入与前两轮哈希/清单核验通过，三个托管会话已回收。\n')
print('Chinese reports and teaching anchor written.')
