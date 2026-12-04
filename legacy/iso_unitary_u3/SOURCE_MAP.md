# 源码来源

shared/src 中 experiment.py、geometry_core.py、run_learning.py 从 runs/20261015_073456/shared/src 原样复制；learning_core.py只作零数字反馈shift适配，差异见 shared/kernel_changes.diff。unitary.py 为本轮新增。配置原样复制。infra/gtask.py 从前轮迁入，只有socket改为run内短相对路径，所有调用均以工作区为cwd。

上级 SPEC.md 决定本轮种子、方法、阈值；底层配置里旧种子列表未使用。所有运行禁止写bytecode。
