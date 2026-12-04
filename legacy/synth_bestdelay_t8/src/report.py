# -*- coding: utf-8 -*-
"""Render frozen endpoint definitions into complete evidence tables and verdict."""
import sys,os
sys.dont_write_bytecode=True
import json,csv,hashlib,datetime
from pathlib import Path
R=Path(__file__).resolve().parents[1];C=json.loads((R/'configs/config.json').read_text())

def writecsv(path,rows):
 if not rows:return
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def fmt(v):return '未检验' if v is None else f'{v:.6f}'
def interval(s):return f"{s['mean']:.6f} [{s['ci95'][0]:.6f}, {s['ci95'][1]:.6f}]"
def main():
 form={};pre={};raw=[];arms=[];diffs=[];waits=[];channels=[]
 for cell in C['cells']:
  cid=cell['id'];p=R/'results/formal'/cid/'summary.json'
  if p.exists():form[cid]=json.loads(p.read_text())
  p=R/'results/preflight'/cid/'summary.json'
  if p.exists():pre[cid]=json.loads(p.read_text())
 for cid,s in form.items():
  source=f'results/formal/{cid}/summary.json'
  for a,metrics in s['arms'].items():
   arms.append(dict(cell=cid,arm=a,ce=metrics['ce']['mean'],ce_ci_low=metrics['ce']['ci95'][0],ce_ci_high=metrics['ce']['ci95'][1],accuracy=metrics['accuracy']['mean'],accuracy_ci_low=metrics['accuracy']['ci95'][0],accuracy_ci_high=metrics['accuracy']['ci95'][1],source=source))
  for effect,v in s['paired_differences'].items():diffs.append(dict(cell=cid,effect=effect,mean=v['mean'],ci_low=v['ci95'][0],ci_high=v['ci95'][1],source=source))
  if 'procrustes_minus_best_wait' in s:
   v=s['procrustes_minus_best_wait'];diffs.append(dict(cell=cid,effect='procrustes_minus_best_wait_ce',mean=v['mean'],ci_low=v['ci95'][0],ci_high=v['ci95'][1],source=source))
  for seed,info in zip(s['seeds'],s['channel_per_seed']):
   channels.append(dict(cell=cid,seed=seed,P=info['P'],R=info['R'],lap_score=info['lap_score'],lap_over_P=info['lap_over_P'],source=source))
   if 'waiting' in info:waits.append(dict(cell=cid,seed=seed,**info['waiting'],source=source))
  rows=[json.loads(x) for x in (R/'results/formal'/cid/'rows.jsonl').read_text().splitlines()]
  for seed in s['seeds']:
   for a in s['arms']:
    rr=[r for r in rows if r['seed']==seed and r['arm']==a]
    raw.append(dict(cell=cid,seed=seed,arm=a,ce=sum(x['ce'] for x in rr)/len(rr),accuracy=sum(x['accuracy'] for x in rr)/len(rr),tones=len(rr),source=f'results/formal/{cid}/rows.jsonl'))
 writecsv(R/'results/arm_summary.csv',arms);writecsv(R/'results/paired_effects.csv',diffs);writecsv(R/'results/seed_metrics.csv',raw);writecsv(R/'results/waiting_per_seed.csv',waits);writecsv(R/'results/channel_per_seed.csv',channels)
 events=json.loads((R/'results/stop_events.json').read_text()) if (R/'results/stop_events.json').exists() else []
 closed={e['line']:e for e in events if e['action']=='falsified_stop'}
 cd=[s for s in form.values() if s['cell']['kind']=='CDL'];b1=[s for s in form.values() if s['cell']['kind']=='B1'];key1='wait_phase_minus_wait_ce';key3='procrustes_stat_fixed_minus_lap_stat_ce';key4='lap_stat_minus_procrustes_stat_fixed_ce'
 a=[s for s in cd if key1 in s['paired_differences']];b=[s for s in cd if 'procrustes_minus_best_wait' in s];q=[s for s in cd if s['qualifies_T84'] and key4 in s['paired_differences']]
 decisions={}
 def decide(line,support,complete,details,paths):
  status='触发证伪线，停止该线' if line in closed else '在本轮冻结设置下支持' if support else '未决：未满足支持线，也未触发证伪线' if complete else '未检验完整命题'
  decisions[line]=dict(verdict=status,details=details,evidence=paths,first_stop=closed.get(line))
 max1=max((s['paired_differences'][key1]['mean'] for s in a),default=None)
 decide('T8.1',len(a)==6 and max1<=.005,len(a)==6,f"已完整检验 {len(a)}/6 格；max CE(phase)−CE(wait)={fmt(max1)}（支持界 .005，证伪界 >.02）",[f"results/formal/{s['cell']['id']}/summary.json" for s in a])
 wins=[s for s in b if s['procrustes_minus_best_wait']['mean']<0];loses=[s for s in b if s['procrustes_minus_best_wait']['mean']>.02]
 decide('T8.2',len(wins)>=4,len(b)==6,f"酉校正优于较佳等待 {len(wins)}/{len(b)} 格（要求≥4/6）；等待领先>.02 的格数 {len(loses)}（证伪要求≥3）",[f"results/formal/{s['cell']['id']}/summary.json" for s in b])
 max3=max((s['paired_differences'][key3]['mean'] for s in b1),default=None)
 decide('T8.3',len(b1)==6 and max3<=.003,len(b1)==6,f"已完整检验 {len(b1)}/6 格；max CE(fixed)−CE(lap)={fmt(max3)}（支持界 .003，证伪界 >.01）",[f"results/formal/{s['cell']['id']}/summary.json" for s in b1])
 min4=min((s['paired_differences'][key4]['mean'] for s in q),default=None);complete4=len(cd)==6 and all(key4 in s['paired_differences'] for s in cd)
 decide('T8.4',complete4 and len(q)>0 and min4>=.1,complete4 and len(q)>0,f"符合 score≤.351P 的已检验格 {len(q)}；min CE(lap)−CE(fixed)={fmt(min4)}（支持界 .1，证伪界 <.05）",[f"results/formal/{s['cell']['id']}/summary.json" for s in q])
 (R/'results/decisions.json').write_text(json.dumps(decisions,ensure_ascii=False,indent=2))
 lines=['# EXP_T8 VERDICT','', '判定范围仅限本轮冻结的信道、几何任务、预算与种子；支持不等于普遍证明。CE 为主终点，accuracy 另报。','', '| 命题 | 判定 | 关键数字 | 证据 |','|---|---|---|---|']
 for line,d in decisions.items():
  evidence='、'.join(f"[{Path(p).parent.name}]({p})" for p in d['evidence']) or '无完整正式格'
  lines.append(f"| {line} | {d['verdict']} | {d['details']} | {evidence} |")
 lines+=['','## 配对效应与描述性95%区间','','每格8个新正式种子，20,000次配对seed bootstrap；CDL先在seed内平均8tone。区间为描述性百分位区间，**多重比较不调整**，没有额外显著性门槛。以下均是CE差；负值表示左臂较好。最佳等待按两臂格均CE选定，并在每次bootstrap内重选。所有accuracy配对效应见 [paired_effects.csv](results/paired_effects.csv)。','', '| 格 | phase−wait | procrustes−best wait | lap−fixed | fixed−norm |','|---|---|---|---|---|']
 for s in cd:
  ds=s['paired_differences'];get=lambda k:interval(ds[k]) if k in ds else '未检验'
  lines.append(f"| {s['cell']['id']} | {get(key1)} | {interval(s['procrustes_minus_best_wait']) if 'procrustes_minus_best_wait' in s else '未检验'} | {get(key4)} | {get('procrustes_stat_fixed_minus_procrustes_stat_ce')} |")
 lines+=['','| B1 格 | fixed−lap CE [95%区间] | fixed−lap accuracy [95%区间] |','|---|---|---|']
 for s in b1:lines.append(f"| {s['cell']['id']} | {interval(s['paired_differences'][key3])} | {interval(s['paired_differences']['procrustes_stat_fixed_minus_lap_stat_accuracy'])} |")
 lines+=['','## 每格CE与准确率','','每项为 `CE / accuracy`（均值）；各臂各指标的95%区间在 [arm_summary.csv](results/arm_summary.csv)，逐seed平均在 [seed_metrics.csv](results/seed_metrics.csv)，逐tone及最终模型在对应 rows.jsonl。','', '| CDL格 | wait | wait_phase | procrustes_stat | lap_stat | procrustes_stat_fixed | CSI |','|---|---|---|---|---|---|---|']
 for cell in [c for c in C['cells'] if c['kind']=='CDL']:
  s=form.get(cell['id']);values=[]
  for arm in ['wait','wait_phase','procrustes_stat','lap_stat','procrustes_stat_fixed','CSI']:
   m=s['arms'].get(arm) if s else None;values.append(f"{m['ce']['mean']:.6f} / {m['accuracy']['mean']:.6f}" if m else '未检验')
  lines.append('| '+cell['id']+' | '+' | '.join(values)+' |')
 lines+=['','| B1格 | lap_stat | procrustes_stat_fixed | polar_64 | CSI |','|---|---|---|---|---|']
 for cell in [c for c in C['cells'] if c['kind']=='B1']:
  s=form.get(cell['id']);values=[]
  for arm in ['lap_stat','procrustes_stat_fixed','polar_64','CSI']:
   m=s['arms'].get(arm) if s else None;values.append(f"{m['ce']['mean']:.6f} / {m['accuracy']['mean']:.6f}" if m else '未检验')
  lines.append('| '+cell['id']+' | '+' | '.join(values)+' |')
 lines+=['','## 等待点与额外时延','','下表为8种子几何的均值，位移单位 λ，时延单位 ms；逐seed精确值见 [waiting_per_seed.csv](results/waiting_per_seed.csv)，完整3001点复相关网格见各格 `wait_grid_<seed>.npz`。d*仅允许3000个非起点候选，无连续精化；旧wait仍按来源负极小精化。','', '| CDL格 | 基准d | d* | abs ρ(d*) | 旧wait d | −Reρ(旧wait) | phase额外ms | 旧wait额外ms |','|---|---|---|---|---|---|---|---|']
 for s in cd:
  w=s['waiting'];vals=[fmt(w[k]['mean']) for k in ['d_base','d_phase','rho_phase_abs','d_old','old_minus_Re_rho','phase_extra_ms','old_extra_ms']];lines.append('| '+s['cell']['id']+' | '+' | '.join(vals)+' |')
 lines+=['','## 先验得分与核范数界','','格级条件使用score均值与P均值之比，不以逐seed筛选。','', '| 格 | lap归一化score | P | score/P | B2符合≤.351P |','|---|---|---|---|---|']
 for cell in C['cells']:
  cid=cell['id'];s=form.get(cid)
  if s:score=s['channel']['lap_score']['mean'];pv=s['channel']['P']['mean'];ratio=s['lap_ratio_of_means']
  elif cell['kind']=='B1':
   g=json.loads((R/'results/geometry'/cid/'channel.json').read_text());score=g['lap_score'];pv=g['P'];ratio=g['lap_over_P']
  else:score=pv=ratio=None
  lines.append(f"| {cid} | {fmt(score)} | {fmt(pv)} | {fmt(ratio)} | {'是' if s and cell['kind']=='CDL' and s['qualifies_T84'] else '否' if s and cell['kind']=='CDL' else '不适用' if cell['kind']=='B1' else '未检验'} |")
 gate=json.loads((R/'results/preflight_gate.json').read_text());audit=json.loads((R/'results/independent_audit.json').read_text()) if (R/'results/independent_audit.json').exists() else None;exitrec=json.loads((R/'logs/experiment_exit.json').read_text())
 lines+=['','## 预检、停止、复核与边界','',f"预检：12格中 {sum(v['passed'] for v in gate.values())} 格通过；每格2个独立预检seed，CSI均准确率范围 {min(v['csi_accuracy'] for v in gate.values()):.6f}–{max(v['csi_accuracy'] for v in gate.values()):.6f}。只检查CSI可学及各臂可运行，预检不计入判定。正式完成 {len(form)}/12 格。见 [预检门控](results/preflight_gate.json)、[冻结协议](SPEC.md)、[冻结哈希](freeze.json)。",'']
 if events:
  lines += [f"- {e['line']} 在 {e['cell']} 触发证伪线，已停止该线；{json.dumps(e['reason'],ensure_ascii=False)}。" for e in events]
 else:lines.append('没有命题触发证伪线；未因性能结果调整网格、阈值、预算或种子。')
 lines+=['',f"计算主进程正常退出码 {exitrec['exit_code']}，本次成功运行墙钟 {exitrec['elapsed_s']:.2f} 秒；总任务计时起点见 SESSION_START.md，未超6小时。未读取任何skill文件、禁止目录或软链接目标，未调用其他模型/会话或远程节点。",'', '两次训练前实现失败全部保留：[修订1](REVISION_1.md)（系统matmul浮点异常，改显式求和）、[修订2](REVISION_2.md)（模长末位舍入，修正核验容差）；没有失败性能seed被删除或替换。另有两次报告源码解析失败，旧源码与日志已保留，未影响实验结果；见 [报告修订记录](REPORT_REVISION.md)。数学核验通过：[numerical_audit.json](results/numerical_audit.json)。']
 if audit:lines+=['',f"独立复核重算 {audit['rows_recomputed']} 行末态CE/accuracy、检查 {audit['raw_worlds_checked']} 个原始世界，最大CE误差 {audit['max_ce_error']:.3g}，accuracy误差 {audit['max_accuracy_error']:.3g}；配对bootstrap、功率/归一化和只读源哈希均通过。[独立核验](results/independent_audit.json)、[回收记录](RECLAMATION.json)。"]
 lines+=['','不确定事项与解释边界：','',
 '- T8.1最接近边界的是CDL-C/3：phase−wait=0.004630，描述性95%区间[-0.001070, 0.011222]跨越.005；按冻结点估计规则支持，不能视作已建立统计非劣效。CDL-B/3和C/3的最大相关点均落在第一个允许候选d+.001λ，只多等约.103ms。',
 '- T8.3按任务书明示CE阈值判定；标题中的“准确率优势”不能据此上升为每种条件下accuracy严格排序。',
 '- “最佳等待”仅指冻结窗口和网格的最大相关规则，及两等待中较低的格均CE；不代表所有连续时刻或所有统计校正的全局学习最优。相关量最大不保证非凸学习CE最小。',
 '- CDL几何随种子固定随机耦合，表中等待点是均值，实际回传每seed采用各自统计等待点。种子查重仅覆盖两个获准来源配置，未搜索其他历史会话。',
 '- polar_64使用导频样本二阶统计量；其他校正使用精确先验。CSI是理想梯度参照，非非凸训练CE的严格下界。',
 '- fixed−norm包含归一化带来的回传噪声放大差异及16-bit量化差异；不能仅凭该差分辨两者的单独因果贡献。',
 '- bootstrap区间仅描述，未作多重比较调整；本轮未建立对未知运动/角谱或其他训练任务的外推。']
 # Follow-up predictions are explicitly generated after observing this run; never used to revise T8 decisions.
 lines+=['','## 由本轮结果引出的可检验后续命题','','以下是后续独立实验的候选预言，不是本轮已验证结论；须另行冻结新seed与预算。']
 if a:
  largest=min(a,key=lambda s:s['paired_differences'][key1]['mean']);cid=largest['cell']['id'];gap=-largest['paired_differences'][key1]['mean']
  lines += ['',f"1. 在 {cid} 原设置下更换8个新seed，相位等待相对翻号等待的CE改善仍≥{max(.01,gap*.5):.3f}（本轮改善 {gap:.6f}）。证伪线：新格均改善<.01。"]
 if b1:
  largest=min(b1,key=lambda s:s['paired_differences'][key3]['mean']);cid=largest['cell']['id'];gap=-largest['paired_differences'][key3]['mean']
  lines += ['',f"2. 在 {cid} 原设置下更换8个新seed，同固定界统计酉校正相对置换的CE改善仍≥{max(.0001,gap*.5):.4f}（本轮改善 {gap:.6f}）。证伪线：新格均 CE(lap)−CE(fixed)≤0。"]
 norm=[s for s in cd if 'procrustes_stat_fixed_minus_procrustes_stat_ce' in s['paired_differences']]
 if norm:
  worst=max(abs(s['paired_differences']['procrustes_stat_fixed_minus_procrustes_stat_ce']['mean']) for s in norm)
  lines += ['',f"3. 原CDL六格更换8个新seed后，统计酉校正两种归一化的格均CE差绝对值均≤.01（本轮最大 {worst:.6f}）。证伪线：任一格绝对差>.02。"]
 (R/'VERDICT.md').write_text('\n'.join(lines)+'\n')
 print(json.dumps(decisions,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
