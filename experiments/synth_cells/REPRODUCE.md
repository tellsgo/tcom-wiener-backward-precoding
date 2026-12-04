# 复现说明

本轮使用系统 Python 3.9、NumPy 2.0.2、SciPy 1.13.1，本机 CPU，BLAS 单线程。未安装依赖。全部代码与配置在本 run 内，原历史目录只读。

复查现有结果（不会重新训练）：

```sh
PYTHONDONTWRITEBYTECODE=1 python3 src/audit.py
PYTHONDONTWRITEBYTECODE=1 python3 src/render_report.py
```

在新复制的独立 run 中复现实验：保留 sources、src、configs、SPEC、freeze.json，移除新副本的 results 子内容（不得删除本轮原始数据），将总墙钟截止重新预注册并冻结后运行 `python3 -u src/experiment.py`。原目录保护：逐格结果目录必须不存在才能训练，不会静默覆盖失败或不利seed。

首次实现失败和冻结保存在 revisions/attempt1/，原始异常另在 logs/failure_*.txt。REVISION_1.md 解释 einsum 修复；模型、网格、种子、阈值及学习预算未改。

逐tone rows.jsonl 含末态模型、训练轨迹、功率和数字反馈计数；每seed raw NPZ保留全部数据、噪声、信道、导频及CDL初相。summary.json 为先seed内平均、后配对bootstrap的完整统计来源。数值总表源路径见每一行 source 列。
