from pathlib import Path
import json,shutil,hashlib,datetime
R=Path(__file__).resolve().parent;W=R.parent.parent;P=R.parent/'20261015_012014'
for d in ['shared/src','shared/configs','infra','figures','E4/src','E4/results','E6/src','E6/results','E5/src','E5/results','tmp']:(R/d).mkdir(parents=True,exist_ok=True)
for n in ['learning_core.py','geometry_core.py','run_learning.py','experiment.py']:shutil.copy2(P/'shared/src'/n,R/'shared/src'/n)
shutil.copy2(P/'shared/configs/config.json',R/'shared/configs/config.json')
shutil.copy2(P/'infra/gtask.py',R/'infra/gtask.py')
# Keep tmux's configuration reads and scratch files inside this run.
p=R/'infra/gtask.py';t=p.read_text();t=t.replace("[TMUX, '-S',", "[TMUX, '-f', '/dev/null', '-S',");p.write_text(t)
h={str(p.relative_to(W)):hashlib.sha256(p.read_bytes()).hexdigest() for root in [W/'input',R.parent/'20261014_234100',P] for p in sorted(root.rglob('*')) if p.is_file() and not p.is_symlink()}
(R/'READONLY_HASHES_BEFORE.json').write_text(json.dumps(h,indent=2))
with (R/'SESSION_START.md').open('a') as f:f.write('\n## 后续加载记录\n\n- 完整读取 TASK_BRIEF_3.md。\n- 完整读取唯一允许的 DT 例外 $PROJECT（仅长任务托管）；不读取其引用的其他 DT 文件。\n- 检查工作目录及祖先 AGENTS.md，未发现适用文件。\n- 读取前两轮 VERDICT.md、第二轮 E1/E2/E3 SPEC 及共享源码、配置、托管脚本作为只读复现材料，不视为本轮替代指令。\n- 至此未访问任何 SKILL.md，未访问被禁止的 skill 软链接或目标；未调用其他会话或模型。\n')
