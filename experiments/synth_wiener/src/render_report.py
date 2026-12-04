"""Post-computation entry point: explicit UTF-8 load of frozen report, editorial fixes only."""
import os,sys
sys.dont_write_bytecode=True
from pathlib import Path
R=Path(__file__).resolve().parents[1]
p=R/'src/report.py'
ns={'__name__':'report_loaded_utf8','__file__':str(p)}
exec(compile(p.read_text(encoding='utf-8'),str(p),'exec'),ns)
ns['make_report']()
v=R/'VERDICT.md';s=v.read_text()
s=s.replace('最大|空间−标量|=', '最大空间与标量CE绝对差=')
s=s.replace('max|gain|=', 'max abs(gain)=')
s=s.replace('以下仅提出，未在本轮增加实验。\n1.', '以下仅提出，未在本轮增加实验。\n\n1.')
s=s.replace('2. 在CDL六格中将lap与procrustes都改为G42常数L归一化后，满足score≥.9P的格CE差≤.05。证伪线：任一合格格差>.10；无合格格记未检验。', '2. 在CDL-A、30 km/h格，用新8seed并将lap与procrustes统一为G42常数L归一化后，CE(lap)−CE(procrustes)仍≤.05。证伪线：差>.10。这检验本轮该格较小差距是否依赖归一化差异；[本轮差距0.011271](results/formal/CDL_A_30/summary.json)。')
s=s.replace('3. 在本轮R≤.35且P≥.8的格，用独立8seed重验空间增益≥.10 CE。证伪线：任一合格格gain<.05；冻结原网格和预算，不扩网格。', '3. 双簇d=1、Δθ=30°的反例可复现：新8seed、原预算下gain仍≤.03 CE。证伪线：gain>.06；不得换seed或调预算。[本轮gain=0.004063，95%区间[0.002080,0.006848]](results/formal/A_d1.0_a30/summary.json)。')
marker='## 各格信道量与训练增益'
extra='''T2.1 的未决来自有限导频臂：TDL-B 的 polar_64 比标量差 0.028470 CE，TDL-C 则好 0.036289 CE；未满足 0.02 的支持门槛，也未达到好过 0.05 的证伪线。精确统计 procrustes 与标量几乎完全相同。[TDL-B](results/formal/TDL_B/summary.json)、[TDL-C](results/formal/TDL_C/summary.json)。

T2.4 仅按预注册点估计门槛获支持，相关系数的 seed 重采样区间较宽，不宜称为稳健的普遍排序。[相关原始重采样](results/correlations.json)。T2.5 的格级选择、分母排除与唯一未命中格均列于[规则明细](results/rule_selection.json)。

'''
s=s.replace(marker,extra+marker)
s=s.replace('- procrustes_stat是C10', '- R、P、G及条件门槛均按完整格8seed均值；CDL每seed固定角耦合的统计量先精确计算。TDL wait预先固定为来源的d=.61负瓣、M=−I，不事后挑两个等待中的更优者。\n- procrustes_stat是C10')
s=s.replace('- 独立模型末态复算', '- 首次数值核验的矩阵乘法异常及报告脚本直接读取的UTF-8异常均保留；前者在预检前作等价einsum实现修复并重新冻结，后者显式UTF-8读取同一冻结源码后成功，未改任何数值判据。详见[RECOVERY.md](RECOVERY.md)。\n- 独立模型末态复算')
v.write_text(s)
