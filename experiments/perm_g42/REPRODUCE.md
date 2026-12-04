# 证据与复现入口

所有文件均在本run；无外部模型、网络或禁止目录依赖。Python3、NumPy2.0.2、SciPy1.13.1；BLAS各进程单线程。正式8种子和全部超参见configs/config.json与SPEC.md。

- 判定：VERDICT.md；主结果results/primary.json；相关results/correlations.json；逐种子results/by_seed.csv。
- 冻结：freeze_precheck.json、freeze_formal.json、freeze_orchestration.json、freeze_acceleration.json。两次执行优化不改实验设计；原源码和每次退出记录都保留。
- 原始数据：results/n{7或9}_a{15或37或73}/world_{seed}.npz。
- 全部候选：assignments.npz；exhaustive/seed_{seed}.npz保存各候选最终W/w/b、CE、accuracy；分块保存运行中的功率记录，aggregate.npz是全部候选×8种子终点。
- 独立核验：src/audit_final.py逐一回读全部分块与种子文件，核对全集完整性、参数/指标有限性、功率、主臂对应、种子及分数排序；主臂全部模型与全集中固定5个索引/种子独立重算测试。
- 从零复算：在工作区内建立另一个全新run，复制源、配置和协议，重建该run冻结清单后按precheck→正式冻结→formal执行；不要在原证据目录覆盖训练结果。运行入口为src/runner.py，stage为precheck或formal；全量正式枚举优先使用等价并行入口src/runner_accelerated.py，但须初始化与其检查点接口一致的空primary/correlation/stop文件，并保留原冻结源记录。
- 已有证据复核：在另一个本地副本内运行python3 -B src/audit_final.py，无需重训数百万模型；跨平台若出现舍入差应记录，不能改阈值或覆盖原始证据。

所有数值结果可由源码、随机种子与保存的世界重建。完整运行成本很高：六格分别枚举7!或9!，每候选8种子、3840训练例和8192测试例；分块及模式复用只优化执行，不减少候选或样本。
