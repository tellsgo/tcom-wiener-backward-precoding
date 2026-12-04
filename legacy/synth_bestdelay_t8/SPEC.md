# EXP_T8 冻结协议

本 SPEC、配置、计算/判定源码在首次信道数值计算及预检前 SHA256 冻结。任务书优先于来源协议。仅本机 CPU、单线程 BLAS；不读禁止目录，不用 skill/子代理/其他模型，不联网、不写工作区外。来源目录只读，复用代码已复制；SOURCE_HASHES.json 记录逐文件来源。总墙钟保守起点 2026-10-25 02:05:00 UTC，截止 08:05:00 UTC；超时保留全部结果，未完整格不用于命题判定。

## 固定模型、数据和学习器

CDL 沿用 T2 的 B 部分六格，顺序 A3/A30/B3/B30/C3/C30。ULA 4Rx 沿 y，2Tx，运动沿 x，3.5 GHz、40 ms、DS300 ns、8 tone (k−3.5) MHz；每簇20射线、4角随机耦合及表值完全继承 sources/T2_config.json。每种子固定几何；每例独立初相，所有回程与前向共享初相。C00=E[FFᴴ]/Nt，C10=E[BFᴴ]/Nt，以该种子几何精确计算，tone平均不充当独立重复。

B1 六格按 hex7×15/37/73°、upa9×15/37/73°顺序；d=.383λ，128等权各向同性角点、阵元间距.5λ、联合Gaussian采样与 G42 完全一致。位置、J0校验、条件采样公式见 sources/G42_SPEC.md；不执行原G42位移候选预检、不扩网格。

所有格：独立±1三消息，标签 1[x0*x1>0]，复2×3编码器、接收 tanh(|y|²) + logistic。每tone训练3840例、batch32、120步、8192独立测试例。Adam lr .025/.06、beta .9/.99、eps 1e−8，接收L2 .001、参数截界4，编码初范数.4、投影≤1/√3，前/回程噪声std .1/.03。各臂共享数据、初始化、信道和噪声。同profile两速度共享随机流，同Nr各B1角度共享随机流，格内8独立seed为统计单位。

## 校正与归一化

回传 g=Bᴴ Mδ。C10=UΣVᴴ，procrustes_stat M=UVᴴ；统计量不访问瞬时测试信道。lap_stat 用 Hungarian 最大化 ∑Re C10[perm[i],i]，Π[perm[i],i]=1，不加公共相位；枚举≤9!分数核验及1e−12并列取字典序第一。得分归一化为 Re tr(C10ᴴΠ)/tr C00，P=∑σ/tr C00。

A：wait 仍用来源 [d,d+3] 的3001点导数网格，取第一个后续 Reρ 负局部极小，brentq精化，M=−I。wait_phase 仅在完全相同网格 linspace(d,d+3,3001)[1:] 的3000个候选点上选 |ρ| 最大者（不连续精化），精确并列取最早者；M=exp(j arg tr C10(d*))I。两等待及 d 处 procrustes_stat 均用 T2 的单位范数发送、16-bit [0,16]范数恢复。CSI用Fᴴδ。记录 d、d*、|ρ(d*)|、old wait d与−Reρ、相对d额外毫秒=(dwait−d)/fd×1000。没有旧wait负极小则保留缺失，不扩窗、不换规则。

B1：lap_stat、procrustes_stat_fixed、polar_64 全用公开 K=8√Nr，发送Mδ/K、回程乘K；CSI理想。polar_64 精确继承 G42：64独立带噪导频对、前向16-bit对称bound4，扣.01I、ridge/floor .02，polar(C10hat Creg⁻¹)，16-bit对称bound32后再次酉投影。此臂是导频估计参照；“所有校正只由二阶统计量构造”理解为它使用导频样本二阶统计量，其余统计臂使用精确先验。

B2：lap_stat和procrustes_stat_fixed用K=16；procrustes_stat用16-bit范数；CSI理想。与A共享同次训练的后两臂，避免重复。固定界不变更噪声。报告 fixed−norm CE 量化归一化影响。该差包括噪声放大与量化协议，不能泛称纯矩阵作用。

## 种子、预检、保存

configs/config.json 冻结8新正式seed、2独立预检seed、独立audit/bootstrap seed；均60-bit随机，已对获准来源配置查重，不能声称穷尽全历史。复用T2和G42的SeedSequence命名空间，正式与预检不交集。

先数学核验，再每格2预检seed跑全部要求臂。预检只确认 CSI 格均准确率≥.90、各可用臂能运行、指标有限及功率约束；不以其他臂性能筛格，不改任何网格/阈值。缺失wait单独影响A；其余有效臂可继续。预检失败不换seed，记未检验。

正式原子单位为一个完整格8seed；不根据单个不利seed中止。CDL联合跑A/B2所需臂，B1单独跑。每seed保留原始信道、输入噪声、相位、导频、几何、矩阵、最终模型、训练轨迹及逐tone CE/accuracy；原始NPZ无损。每臂结果随完成落盘，失败原样保存；不覆盖旧目录。

## 统计和判定

先每seed内8tone平均，再以8seed配对；20,000次seed bootstrap百分位描述性95%区间，不做多重比较校正，不将区间当新增门槛。B1一个tone。保存bootstrap索引及每项重采样均值。报告CE主终点及accuracy；T8.3标题含“准确率”但其明确阈值用CE，判定严格用CE，accuracy另报。

T8.1：六格 mean CE(wait_phase)−mean CE(wait)≤.005 才支持；任一>.02立即证伪；其余未决，缺格不支持全称。
T8.2：至少4格 mean CE(procrustes_stat)<min(mean CE(wait),mean CE(wait_phase)) 支持；至少3格 mean CE(procrustes_stat)−min等待CE>.02 即证伪。先取各臂格均值再选较佳等待，不先逐seed取min。最佳等待差的区间也在每次配对重采样后重新选两个臂均值的min，同时保存对两等待各自的固定配对差。
T8.3：B1六格 mean CE(fixed)−mean CE(lap)≤.003支持；任一>.01即证伪；其余未决。
T8.4：六CDL格中以8seed均值 lap_score≤.351×P 定义符合格；每符合格 mean CE(lap)−mean CE(fixed)≥.1支持；任一符合格差<.05证伪；无符合格未检验。所有格报告lap_score、P和比例；归一化差额外报告。

证伪优先、阈值均为原任务严格不等式。每完整格判定并记录时间戳；关闭后不重开。A两线共享等待臂：只要任一仍开放，继续其所需等待数据；不称为关闭命题追加检验。两线均关闭后停止后续等待训练。T8.4关闭后停止后续lap和fixed专用CDL训练；A仍需的procrustes/CSI可继续。T8.3关闭后停止后续B1训练。关闭导致的后续格标明未检验，而非为补齐表格继续训练。可继续计算全部六格的无训练几何描述，不能追加关闭线性能检验。不利seed完整保留。

## 审核和交付

核验PSD/平方根、极因子trace与酉性、LAP方向/最优性、wait_phase网格和标量trace一致性、原学习器复梯度；最后从保存的模型与原始测试数据独立复算每行CE/accuracy，检查种子/每tone覆盖、归一化、功率与冻结/只读源哈希。实现错误可修复但先保留旧源码/冻结/失败证据并说明，不改变设计。交付 VERDICT.md 每命题一行判定/关键数字/证据路径；附全表、预检/停止/不确定事项、1–3个附证伪线的后续命题；日志、源码、原始结果、SESSION_START及回收记录均在本run。
