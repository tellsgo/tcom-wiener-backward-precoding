# 本次检验入口

先读VERDICT.md，再按证据路径查看。所有实验阈值见V0–V6/SPEC.md；主统计在PRIMARY_RESULTS.json；1176条训练的预算在BUDGET_LEDGER.csv；图figures/evidence.png/pdf仅为8种子均值，置信区间见主统计。输入122文件hash未变，6个gtask任务exit=0且PID/会话消失，见FINAL_CHECKS.json、RECLAMATION.json。

不直接覆盖重跑：复制整个run到新runs目录，改唯一任务名、重新冻结，使用infra/gtask.py启动shared/src/experiment.py V1/V2/V3/V5、V3/src/message.py和V4/src/probe.py。共享模块是从input复制而来，输入不参与写入。V0代码和V6下载/提取失败均保留。分析脚本analyze.py，报告脚本make_reports.py，回收脚本closeout.py；原命令在各job.json。
