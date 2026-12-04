# 本轮交付入口

- 结论与待决定：[VERDICT.md](VERDICT.md)
- 公式与边界：[TEACHING_ANCHOR.md](TEACHING_ANCHOR.md)
- 逐行成本：[BUDGET_LEDGER.csv](BUDGET_LEDGER.csv)
- 原始结果：E4/E6/E5 的 results/all_runs.json；调参：E6/results/tuning_all_runs.json。
- 每实验含SPEC、src入口、SOURCE_MAP、冻结哈希、原始数据、日志、REPORT、RECLAMATION；全部依赖源码在本run/shared/src，无外部运行依赖。
- 核验：[INTEGRITY.json](INTEGRITY.json)、[RECLAMATION.json](RECLAMATION.json)
- 可重建图：figures/plot_evidence.py、E4_data.csv、E6_data.csv，以及PNG/PDF。

从已有原始行重建统计与图（不再训练）：`PYTHONDONTWRITEBYTECODE=1 python3 analyze.py`，`PYTHONDONTWRITEBYTECODE=1 python3 figures/plot_evidence.py`。训练入口E4/E6/E5/src/launch.py；若重跑应复制为新的run并保留当前结果，勿覆盖本冻结证据。
