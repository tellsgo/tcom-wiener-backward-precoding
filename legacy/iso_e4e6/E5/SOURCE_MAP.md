# 源码

入口 src/launch.py，实际执行共享 ../shared/src/round3.py，及同目录 experiment.py（几何）、run_learning.py（世界/估计）、learning_core.py（训练）、geometry_core.py（量化）。均从前轮复制到本run，无运行时外部源码引用。freeze_manifest.json含完整依赖hash。
