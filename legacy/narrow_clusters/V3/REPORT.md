# V3

全部冻结设置如下；表中为8独立种子均值，各位移并非独立重复。主统计见run根PRIMARY_RESULTS.json。

| 设置 | 方法 | CE | 准确率 |
|---|---|---:|---:|
| broad/0.3 | csi | 0.147754 | 96.893% |
| broad/0.3 | doppler | 0.147225 | 96.466% |
| broad/0.3 | phase | 0.147605 | 96.422% |
| broad/0.3 | phase1 | 0.516091 | 74.324% |
| broad/0.3 | phase2 | 0.147786 | 96.352% |
| broad/0.3 | scalar | 0.147605 | 96.422% |
| broad/0.45 | csi | 0.147754 | 96.893% |
| broad/0.45 | doppler | 0.595934 | 68.359% |
| broad/0.45 | phase | 0.148087 | 96.513% |
| broad/0.45 | phase1 | 0.282799 | 89.259% |
| broad/0.45 | phase2 | 0.149677 | 96.390% |
| broad/0.45 | scalar | 0.148087 | 96.513% |
| broad/0.55 | csi | 0.147754 | 96.893% |
| broad/0.55 | doppler | 0.685426 | 55.418% |
| broad/0.55 | phase | 0.148132 | 96.487% |
| broad/0.55 | phase1 | 0.149337 | 96.378% |
| broad/0.55 | phase2 | 0.149337 | 96.378% |
| broad/0.55 | scalar | 0.148132 | 96.487% |

| 任务 | phase版本−scalar | 配对CE差/95%区间 | 0.02非劣 |
|---|---|---|---|
| geometry | phase | 2.1697816e-08，95% CI [-6.950113e-09, 5.6680726e-08]，正差种子5/8 | True |
| geometry | phase2 | 0.00099208884，95% CI [-0.00052500669, 0.002605151]，正差种子6/8 | True |
| geometry | phase1 | 0.16813422，95% CI [0.1423817, 0.19199696]，正差种子8/8 | False |
| message | phase | 2.5151485e-08，95% CI [1.9475769e-09, 4.833417e-08]，正差种子6/8 | True |
| message | phase2 | 0.0087182987，95% CI [0.0072780669, 0.010358837]，正差种子8/8 | True |
| message | phase1 | 0.021597555，95% CI [0.019001471, 0.024105498]，正差种子8/8 | False |

消息逐格结果见results/message_summary.json，完整144条训练参数/BLER/预算见message_runs.json。连续phase与scalar平均BLER均2.0950%；2bit为2.3010%；1bit为2.6586%；CSI为1.6571%。
连续phase差异由Adam尺度抵消解释。1bit在几何任务已触发显著劣于标量的证伪线，没有继续调相位码本。2bit满足预设非劣界，但消息CE仍比标量高0.00872，不能称完全等效。范数量化截断见DEVIATIONS.md和INTEGRITY.json。

全部方法的原始轨迹、初末参数、估计校准量、预算和失败记录均保留。定义和停止规则见SPEC.md，运行日志、退出和主机信息见results/phase-*及RECLAMATION.md。
