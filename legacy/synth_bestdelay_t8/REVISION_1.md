# 实现修订1

首次冻结后数学核验在首个CDL格的网格相关matmul处报 FloatingPointError: divide by zero encountered in matmul；尚未预检或训练，没有性能数据。
Mac系统NumPy矩阵乘法异常标志为疑似原因，尚不能据此断言底层根因。按来源代码惯例改用显式einsum求和，不屏蔽浮点检查。数学公式、网格、阈值、种子、预算均不变。所有新写的矩阵乘法统一替换；首次源码/冻结/日志/退出记录保存在 revisions/attempt1，原异常文件仍在 logs。重新冻结后从数学核验开始。
