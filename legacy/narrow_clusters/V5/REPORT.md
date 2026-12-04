# V5

全部冻结设置如下；表中为8独立种子均值，各位移并非独立重复。主统计见run根PRIMARY_RESULTS.json。

| 设置 | 方法 | CE | 准确率 |
|---|---|---:|---:|
| isotropic/0.35 | csi | 0.140873 | 97.125% |
| isotropic/0.35 | phase | 0.149781 | 96.268% |
| isotropic/0.35 | raw | 0.148734 | 96.300% |
| isotropic/0.4 | csi | 0.140873 | 97.125% |
| isotropic/0.4 | phase | 0.519683 | 70.845% |
| isotropic/0.4 | raw | 0.701236 | 52.957% |
| isotropic/0.45 | csi | 0.140873 | 97.125% |
| isotropic/0.45 | phase | 0.149805 | 96.533% |
| isotropic/0.45 | raw | 0.893628 | 40.706% |
| isotropic/0.55 | csi | 0.140873 | 97.125% |
| isotropic/0.55 | phase | 0.142495 | 96.747% |
| isotropic/0.55 | raw | 0.861826 | 46.245% |
| isotropic/0.7 | csi | 0.140873 | 97.125% |
| isotropic/0.7 | phase | 0.141682 | 96.786% |
| isotropic/0.7 | raw | 0.937344 | 37.938% |
| isotropic/0.85 | csi | 0.140873 | 97.125% |
| isotropic/0.85 | phase | 0.354384 | 83.690% |
| isotropic/0.85 | raw | 0.745913 | 49.678% |
| isotropic/0.9 | csi | 0.140873 | 97.125% |
| isotropic/0.9 | phase | 0.341777 | 87.067% |
| isotropic/0.9 | raw | 0.278105 | 90.942% |
| isotropic/1.05 | csi | 0.140873 | 97.125% |
| isotropic/1.05 | phase | 0.143982 | 96.646% |
| isotropic/1.05 | raw | 0.143921 | 96.625% |
| isotropic/1.2 | csi | 0.140873 | 97.125% |
| isotropic/1.2 | phase | 0.145622 | 96.574% |
| isotropic/1.2 | raw | 0.146064 | 96.584% |
| isotropic/1.35 | csi | 0.140873 | 97.125% |
| isotropic/1.35 | phase | 0.366974 | 84.700% |
| isotropic/1.35 | raw | 0.294896 | 88.948% |
| isotropic/1.4 | csi | 0.140873 | 97.125% |
| isotropic/1.4 | phase | 0.593294 | 64.288% |
| isotropic/1.4 | raw | 0.712343 | 50.183% |
| isotropic/1.45 | csi | 0.140873 | 97.125% |
| isotropic/1.45 | phase | 0.169342 | 95.483% |
| isotropic/1.45 | raw | 0.854205 | 44.832% |

主终点第一负瓣−第二正瓣raw CE：0.70263871，95% CI [0.66633839, 0.74696164]，正差种子8/8。
J0零点：[0.38273987478100613, 0.8785477175054349, 1.3772835735120985]；网格rho与J0最大差2.37e−16。主内部点第二正瓣平均准确率94.05%，第一负瓣41.63%。靠近零点的弱幅度/估计不稳未被隐藏，0.9与1.35λ不保证达到CSI。

全部方法的原始轨迹、初末参数、估计校准量、预算和失败记录均保留。定义和停止规则见SPEC.md，运行日志、退出和主机信息见results/phase-*及RECLAMATION.md。
