from pathlib import Path
import os,sys,json,hashlib
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'shared/src'))
for v in ['E4','E6','E5']:
 (R/v/'src/launch.py').write_text(f'''import pathlib,sys
R=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'shared/src'))
import round3
if __name__=='__main__':round3.main('{v}')
''')
 (R/v/'SOURCE_MAP.md').write_text('''# 源码

入口 src/launch.py，实际执行共享 ../shared/src/round3.py，及同目录 experiment.py（几何）、run_learning.py（世界/估计）、learning_core.py（训练）、geometry_core.py（量化）。均从前轮复制到本run，无运行时外部源码引用。freeze_manifest.json含完整依赖hash。
''')
import round3
for v in ['E4','E6','E5']:round3.freeze(v)
print('All three specs and source dependencies frozen before any numerical run.')
