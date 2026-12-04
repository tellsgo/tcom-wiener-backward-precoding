# 教学锚点：相位作用于哪个量？

关键位置：`shared/src/learning_core.py` 的 `World.backward`、`train` 中 `gx=.../np.conj(alpha)`；本轮实现见 `shared/src/experiment.py:phase_alpha`。H1–H4 的判断都依赖这个共轭。

以实内积定义复参数梯度：dL = Re⟨g,dW⟩。若有条件均值确实满足 E[H_r|H_f]=ρH_f，且回程创新对全部前向信息独立，则

```
g_true = H_f^H δ
E[g_raw | forward information] = conj(ρ) g_true
cos_real(g_true, E[g_raw]) = cos(arg ρ)       (ρ≠0, g_true≠0)
phase-only post multiplier = exp(+i arg ρhat)
scalar post multiplier = 1/conj(ρhat)        (本实现幅度floor为0.1)
```

因此“把回程信道乘 exp(-i arg ρhat)”与“把收到的梯度乘 exp(+i arg ρhat)”一致。若把负号直接施加于已经共轭过的梯度，会再次旋转，不能算有效的H3检验。V0的迹比与任务书相同，但任务书正空间相位与输入的负空间相位导致完整C00、C10不同；完整矩阵始终采用输入约定。

实际几何的严格公式是

```
A = C10 C00^{-1}
E[H_r^H δ | forward information] = H_f^H A^H δ
```

迹系数ρ并不自动给出 A=ρI。V0中矩阵标量化失配可达约1.05，平均梯度余弦仍吻合到0.00566，说明任务平均发生了抵消，不能把该现象提升为任意接收机、损失、状态的恒等式。“幅度只影响步长”也仅限无噪声均值：创新、导频误差、反向噪声、有限步长均会影响学习。

对一般实线性局部反传映射P（含实参数投影或归一化Jacobian），先定义

```
u = E[P(g_true)]
v = E[P(-i g_true)]
c = ||u||² + i <u,v>_real
< u, E[P(conj(ρ)g_true)] >_real = Re(conj(ρ)c)
```

下降需右边为正。该公式在标量失配假设下是代数恒等式，不需要“强相关极限”；强相关只是使arg c显著偏离0的一种方式。复线性P下v=-iu，c实正。实参数不保证<u,v>非零。本轮实线性分支arg c最大绝对值0.110°；确定性c=1+i反例才把相位边界移到135°。

V4归一化分支有特别的陷阱：输入信道的两个发射列独立同分布且proper Gaussian，故单时隙 y=H_f x+n 的条件分布只依赖||x||²。强制每例||x||=1之后，y的分布与标签及编码器方向无关，期望损失对编码器平坦。此时样本梯度的“死线”会漂移，但总体梯度本来为零；余弦和非零c不是稳定总体判据。V4中这些结果保留为失效诊断，不当作非圆对称机制证据。

H3还有一个优化器解释：对每次更新施加同一正标量k，Adam的m乘k、v乘k²，因此除epsilon项外更新保持不变。连续相位与标量在两个任务上CE差仅约2×10^-8，主要是该尺度抵消；这不证明相位法提高了梯度SNR，也不证明SGD下仍等效。
