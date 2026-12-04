# CHAXIN_U2b 交付入口

- [GATE_VERDICT.md](GATE_VERDICT.md)：六项判定、逐条归约、证明与反例、历史实验比较、最关键残差。
- [SESSION_START.md](SESSION_START.md)：任务范围、隔离边界和执行记录。
- [LITERATURE_AUDIT.md](LITERATURE_AUDIT.md)：原文定位、归属交叉核对和检索边界。
- [曲线](figures/channel_scan.png)：原始双点簇及有限角宽敏感性。
- [numerical_summary.json](numerical_summary.json)：精确阈值、下界反例、正迹但上升反例和数值核验。

复现信道试算：

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 channel_scan.py
```

依赖 NumPy、SciPy、Matplotlib；无训练，无 GPU，无模型调用。脚本以其自身目录为输出目录。主模型为等功率双点簇；点簇协方差秩亏，不计算其 A。有限角宽用均匀谱 ±1°/±5°，均明确为补充假设。几何和曲线数据存入 CSV。旧实验仅只读核对报告，不重跑其训练。

source_manifest.json 保留最初下载与 Kuhn 失败；source_manifest_extra.json 记录后续成功来源及未取得的引用。数学结论不依赖失败来源。两次脚本编辑阶段括号语法错误在正式计算前修正，未产生被用于判定的失败数值；详见 SESSION_START.md。
