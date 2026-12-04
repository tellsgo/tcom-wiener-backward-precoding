# U1–U4 判定

运行目录：`$WORK/2026-10-15/physical-bp-phase-verify/runs/20261015_084024_unitary`。数值差均为CE；方括号是8种子配对bootstrap双侧95%区间。完整训练480条（U3 336、U4 144），无丢弃、无调参。判定限于冻结设定。

|命题|判定与关键数字|证据|
|---|---|---|
|U1|证明成立：max Re tr(XM)=‖X‖_*；wpolar最大化加权主项，polar最大化未加权迹，不能推出polar≥diagu/shift/phase。|[证明](MATH_U1.md)、[固定构造](U1/results/constructive_check.json)|
|U2|精确完整排序7/9成立、2/9例外，未触发“多数失败”线；全称顺序不成立。wpolar在9/9达到主项上界。例：isotropic/.38274 shift .579219>polar .575737；k50/.4 phase .979248>polar .870721。部署均值4/9有例外。|[主表](U2_table.csv)、[报告](U2/REPORT.md)、[逐种子](U2/results/by_seed.csv)|
|U3|a通过非劣：wpolar−polar -0.000191 [-0.000562, 0.000235]；b通过改善线：phase−shift 0.257031 [0.219286, 0.302228]；c触发证伪线：phase−diagu -0.269805 [-0.321350, -0.218299]，8/8恶化。d=.5时shift CE=0.138738，polar=0.137442，CSI=0.138678（描述性）。|[主终点](U3/results/primary.json)、[全部训练](U3/results/all_runs.json)、[图](figures/U3.png)|
|U4|双几何单调预言在本部署下被证伪：宽谱/.5的pinv_lo−polar为.092186→.099217→.084600，最大噪声不大于最小；端点差-0.007585 [-0.022824, 0.000722]，不能声称显著下降。isotropic/.3为.003031→.003122→.004318，符合三档均值单调。|[主终点](U4/results/primary.json)、[全部训练](U4/results/all_runs.json)、[限制与截幅](U4/REPORT.md)、[图](figures/U4.png)|

shift为严格0数字反馈，采用公开固定幅度界；其它物理方法保留每例16bit范数反馈。每臂导频、RF、矩阵/相位共享与控制bit分别见[BUDGET_LEDGER.csv](BUDGET_LEDGER.csv)。U4有1个种子的pinv_lo矩阵截幅（跨三档复用），不利结果全部保留；无截幅理想伪逆尚未检验。

## 待决定清单

- 若开展下一轮，是否采用“零额外校准/矩阵反馈，但保留每样本范数bit”的另一种shift定义？本轮已按总数字反馈为0完成，不需要该决定才能解释当前结果。
- 是否另立预注册任务，用更宽或自适应量化范围检验无截幅pinv_lo？本轮宽谱证伪线已触发，未扩范围重跑，当前结果不能回答理想无截幅版本。

这些是未来实验设计选择；本轮交付无阻塞事项。冻结与只读完整性、结果回核和进程回收见[FINAL_CHECK.json](FINAL_CHECK.json)、[RECLAMATION.json](RECLAMATION.json)。

完整性说明：原始894个只读文件全部未修改或删除；收尾期间其他run目录出现新增文件，未读取其内容或触碰。严格全目录清单检查的失败证据见[file_inventory_check_attempt1.json](file_inventory_check_attempt1.json)。
