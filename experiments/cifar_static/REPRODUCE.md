# 复现与文件入口

科学规范见 SPEC.md；任务书完整副本见 sources/TASK_BRIEF_EXP_T5.md；冻结内容及SHA256见 freeze.json。

## 源码
- src/base.py：从只读原 CIFAR 管线复制的网络、数据及增强，不修改网络配方。
- src/channels.py：EXP_T2 的 CDL 射线参数与耦合、解析空间统计、精确 Jakes 时间核、等待点；产生固定配对信道 bank。
- src/train.py：MMSE 分割学习及五臂回传、逐 epoch 日志、模型终态。
- src/audit.py：实际 bank 的经验协方差与解析值、联合协方差正定性、极因子目标、OTA 行/列方向。
- src/launch.py：预检门槛、独立正式种子、GPU空闲核验、配对调度、失败/超时处理。
- src/report.py：配对 bootstrap、冻结命题判定、报告生成。
- src/bootstrap_host.py：节点既有gtask的限定目录副本入口；不读取或调用任何数字分身技能。
- src/monitor.py：只观察本轮任务；45秒采样，完成后退出。

## 节点命令（仅在新复现实验目录中使用，不重复提交已有任务）
原环境路径不存在，本轮实际只读复用 `python3`；版本见 logs/environment.json。数据只读 `$DATA/cifar10_hf/cifar10.npz`。

设置 PYTHONDONTWRITEBYTECODE=1，TMPDIR、TMUX_TMPDIR、XDG_CACHE_HOME、TORCH_HOME、CUDA_CACHE_PATH 到授权目录内，再运行 `python3 src/bootstrap_host.py`。该入口使用本轮唯一任务名，并拒绝同名重复启动。截止时间冻结在 configs/config.json，重现实验必须另立SPEC，不可直接延长本轮时间。

单次训练命令形式：`<python> src/train.py --stage preflight --cell TDL --seed 51024001 --arm CSI`。须先由 channels.make_bank 生成相同种子信道bank，并通过 freeze_check。不要在本轮目录覆盖已有结果。

## 结果
- results/preflight_gate.json：预检通过/停止证据。
- results/preflight/ 与 results/formal/：逐种子逐epoch JSONL、部分进度 partial.json、完成的 JSON、终态 pt。
- results/banks/：实际前向/基础回传/等待回传信道 npz；统计、射线参数及原始场随机变量（CDL）随同保存。TDL 完整实际信道已保存，可由种子与精确核再生。
- results/summary.json：正式均值、所有臂对差值及20,000次配对bootstrap 95%区间、来源路径、80%/90% epoch。
- results/events.json：启动、完成、失败、命题停止事件。
- logs/：逐训练stdout、环境、审计失败（若有）、GPU快照、监控。
- hosting/：gtask任务定义、主日志、终止状态。回收时不复制活动socket。
- RECLAMATION.md：结束后的GPU与进程检查、下载核验及边界说明。
