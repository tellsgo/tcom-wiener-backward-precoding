# EXP_T5 判定

正式判定基于固定四种子最后 epoch 的平均测试准确率。预检不纳入正式分析。

| 命题 | 判定 | 关键数字和证据 |
|---|---|---|
| T5.1 | 触发证伪线 | {"cell": "TDL", "means": {"none": 14.21, "phase_stat": 15.75, "unitary_stat": 15.6975, "wait": 86.10249999999999, "CSI": 93.72500000000001}}；[汇总](results/summary.json)、[预检门槛](results/preflight_gate.json) |
| T5.2 | 未获支持（未触发证伪线） | {"cell": "CDL_A_3", "means": {"none": 91.9025, "phase_stat": 91.01750000000001, "unitary_stat": 92.73750000000001, "wait": 92.72500000000001, "CSI": 93.91499999999999}}；[汇总](results/summary.json)、[预检门槛](results/preflight_gate.json) |
| T5.3 | 触发证伪线 | {"cell": "CDL_B_30", "means": {"none": 21.6875, "phase_stat": 60.11, "unitary_stat": 80.03999999999999, "wait": 64.92, "CSI": 93.8725}}；[汇总](results/summary.json)、[预检门槛](results/preflight_gate.json) |
| T5.4 | 本固定实验支持 | {"success_cells": 3}；[汇总](results/summary.json)、[预检门槛](results/preflight_gate.json) |
| T5.5 | 本固定实验支持 | {"wait_minus_unitary_pp": {"CDL_A_3": -0.012500000000002842, "CDL_B_30": -15.11999999999999}}；[汇总](results/summary.json)、[预检门槛](results/preflight_gate.json) |

## 预检记录

{
  "passed": true,
  "reason": "All six CSI >=85%; all 30 preflight runs complete",
  "seeds": [
    51024001,
    51024002
  ]
}

## 正式逐格结果

### TDL
R=0.000000，P=0.000000；规则选 wait，落后最优候选 0.000 pp。统计来源：results/banks/TDL_<seed>_stats.json。

| 臂 | 最终准确率均值 (%) | 达到80% epoch（4种子） | 达到90% epoch（4种子） |
|---|---:|---|---|
| none | 14.210 | [None, None, None, None] | [None, None, None, None] |
| phase_stat | 15.750 | [None, None, None, None] | [None, None, None, None] |
| unitary_stat | 15.697 | [None, None, None, None] | [None, None, None, None] |
| wait | 86.102 | [29, 31, 29, 29] | [None, None, None, None] |
| CSI | 93.725 | [6, 7, 8, 7] | [28, 26, 28, 27] |

None 表示40 epoch内未达到。逐种子原始数据与来源见 results/summary.json 的 sources 字段。

| 配对差 (pp) | 均值 | 描述性95% CI |
|---|---:|---|
| none minus phase_stat | -1.540 | [-4.950, 2.455] |
| none minus unitary_stat | -1.487 | [-3.820, 0.845] |
| none minus wait | -71.892 | [-74.190, -69.595] |
| none minus CSI | -79.515 | [-81.525, -77.505] |
| phase_stat minus unitary_stat | 0.052 | [-3.120, 3.225] |
| phase_stat minus wait | -70.352 | [-72.120, -68.957] |
| phase_stat minus CSI | -77.975 | [-79.940, -76.265] |
| unitary_stat minus wait | -70.405 | [-73.077, -67.653] |
| unitary_stat minus CSI | -78.028 | [-80.553, -75.540] |
| wait minus CSI | -7.623 | [-7.915, -7.335] |
### CDL_A_3
R=0.249408，P=0.645533；规则选 unitary_stat，落后最优候选 0.000 pp。统计来源：results/banks/CDL_A_3_<seed>_stats.json。

| 臂 | 最终准确率均值 (%) | 达到80% epoch（4种子） | 达到90% epoch（4种子） |
|---|---:|---|---|
| none | 91.903 | [18, 15, 16, 19] | [35, 34, 34, 35] |
| phase_stat | 91.018 | [19, 18, 19, 16] | [37, 36, 36, 35] |
| unitary_stat | 92.738 | [13, 11, 12, 13] | [31, 30, 31, 33] |
| wait | 92.725 | [13, 9, 14, 10] | [31, 32, 33, 29] |
| CSI | 93.915 | [7, 6, 6, 8] | [26, 27, 28, 26] |

None 表示40 epoch内未达到。逐种子原始数据与来源见 results/summary.json 的 sources 字段。

| 配对差 (pp) | 均值 | 描述性95% CI |
|---|---:|---|
| none minus phase_stat | 0.885 | [0.680, 1.090] |
| none minus unitary_stat | -0.835 | [-1.093, -0.658] |
| none minus wait | -0.823 | [-0.980, -0.620] |
| none minus CSI | -2.012 | [-2.130, -1.890] |
| phase_stat minus unitary_stat | -1.720 | [-1.892, -1.498] |
| phase_stat minus wait | -1.708 | [-2.015, -1.460] |
| phase_stat minus CSI | -2.898 | [-3.152, -2.650] |
| unitary_stat minus wait | 0.012 | [-0.285, 0.310] |
| unitary_stat minus CSI | -1.177 | [-1.317, -1.000] |
| wait minus CSI | -1.190 | [-1.390, -0.973] |
### CDL_B_30
R=0.104439，P=0.221666；规则选 unitary_stat，落后最优候选 0.000 pp。统计来源：results/banks/CDL_B_30_<seed>_stats.json。

| 臂 | 最终准确率均值 (%) | 达到80% epoch（4种子） | 达到90% epoch（4种子） |
|---|---:|---|---|
| none | 21.688 | [None, None, None, None] | [None, None, None, None] |
| phase_stat | 60.110 | [None, None, None, None] | [None, None, None, None] |
| unitary_stat | 80.040 | [35, 35, None, 32] | [None, None, None, None] |
| wait | 64.920 | [None, None, None, None] | [None, None, None, None] |
| CSI | 93.873 | [7, 7, 6, 8] | [25, 25, 26, 28] |

None 表示40 epoch内未达到。逐种子原始数据与来源见 results/summary.json 的 sources 字段。

| 配对差 (pp) | 均值 | 描述性95% CI |
|---|---:|---|
| none minus phase_stat | -38.422 | [-46.995, -28.113] |
| none minus unitary_stat | -58.352 | [-63.595, -51.245] |
| none minus wait | -43.233 | [-50.760, -35.705] |
| none minus CSI | -72.185 | [-74.460, -69.910] |
| phase_stat minus unitary_stat | -19.930 | [-25.280, -14.580] |
| phase_stat minus wait | -4.810 | [-12.067, 1.403] |
| phase_stat minus CSI | -33.763 | [-42.680, -25.320] |
| unitary_stat minus wait | 15.120 | [9.485, 24.217] |
| unitary_stat minus CSI | -13.833 | [-19.515, -10.488] |
| wait minus CSI | -28.953 | [-36.350, -21.555] |

## 统计限制与不确定事项

- 20,000次配对bootstrap，95%区间为描述性；多重比较不调整。不足四个正式种子不计算正式判定。
- 预检失败时不能将其解释成 T5.1–T5.5 被证伪；正式格均标未检验。
- 角耦合按每种子固定、相位/位置每100 updates重抽；TDL未指定步进速度，沿用原管线1m/s。详见冻结 SPEC.md。
- T5.4 用格内平均R/P选择固定臂；并未训练额外自适应切换策略。
- CUDA浮点运算可能有硬件数值非确定性；随机流与初始化哈希用于核查配对。
- 节点原指定venv路径不存在；实际环境与托管路径见 logs/environment.json 和 HOSTING.md。

## 后续可检验命题

1. 若预检存在CSI低于85%，先独立复验固定4×4链路的CSI门槛是否稳定成立；证伪线：新的预注册两个种子中任一40 epoch最终测试准确率低于85%。该复验本轮不执行。
2. 比较MMSE合并前梯度统计与原始C10极因子的匹配：预注册“合并后有效梯度相关性与训练差值同向”；证伪线：至少两个固定格中相关性排序与最终准确率排序反向。该分析本轮不扩展执行。
