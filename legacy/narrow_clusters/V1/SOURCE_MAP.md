# V1 源码与复现

本实验执行源码在 `../shared/src/experiment.py`（相对于run为shared/src/experiment.py），依赖learning_core.py、run_learning.py、geometry_core.py及shared/configs/config.json。准确hash见本实验freeze_manifest.json；原执行命令见infra/task_state中的job.json。src/launch.py是事后生成的便利入口，未用于原执行。

不要直接重跑覆盖本次结果；复制整个run到新的runs目录并使用新gtask任务名，再执行对应入口。
