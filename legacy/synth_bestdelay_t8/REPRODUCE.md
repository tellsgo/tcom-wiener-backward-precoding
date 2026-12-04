# 复现与证据导航

本机系统Python3.9，NumPy2.0.2，SciPy1.13.1；未安装依赖，仅CPU，BLAS单线程。版本实际记录见logs/environment.json。

在工作区根目录复核保存的模型和统计（不训练）：

```sh
PYTHONDONTWRITEBYTECODE=1 python3 runs/20261025_020539_exp_t8/src/audit_results.py
PYTHONDONTWRITEBYTECODE=1 python3 runs/20261025_020539_exp_t8/src/report.py
```

如需重新训练，复制sources/src/configs/SPEC到工作区内新的独立run，保留本轮全部证据不动；先注册新的墙钟截止并重新冻结，再运行新副本src/experiment.py。不要直接在本run重跑训练：结果目录使用exist_ok=False阻止覆盖，也不得删除失败记录规避。本轮原始种子在configs/config.json，准确复现时保留它们，后续独立检验则另外预注册新种子。

results/formal每格summary.json含完整格、逐seed与bootstrap区间；rows.jsonl含逐tone指标、最终模型及轨迹；raw_<seed>.npz含训练/测试信道、数据、噪声、导频及CDL初相。geometry和matrices文件给出统计先验与校正；wait_grid包含3001点网格及复ρ。bootstrap.npz保留20000次配对索引和重采样均值。

results/preflight保留两个独立预检种子的同类全部证据；results/geometry为B1解析几何。arm_summary.csv、seed_metrics.csv、paired_effects.csv、waiting_per_seed.csv、channel_per_seed.csv提供可导入表格。

失败的训练前数学核验及报告解析源码均在revisions；未删除失败原始记录、未更换seed。freeze.json仅锁定设计/配置/实验源码；后续生成的独立核验/报告/收尾脚本由ARTIFACT_MANIFEST.json另记哈希，不冒充预注册源码。
