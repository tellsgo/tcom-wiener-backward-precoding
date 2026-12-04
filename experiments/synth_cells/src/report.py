"""Reconstruct all inferential endpoints from saved per-tone rows, then render verdict."""
import os,sys
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import json,csv,hashlib,datetime,itertools
import numpy as np
from scipy.stats import spearmanr
import experiment as E
R=E.R;C=E.C

def correlation(summaries):
 if len(summaries)<3:return None
 gs=np.array([s['channel']['G']['per_seed'] for s in summaries]);rs=np.array([s['channel']['R']['per_seed'] for s in summaries]);ys=np.array([s['gain']['per_seed'] for s in summaries])
 def rho(a,b):
  v=float(spearmanr(a,b).statistic);return v if np.isfinite(v) else None
 rr=np.random.default_rng(C['bootstrap_seed']);samples=[]
 for _ in range(256):
  ix=rr.integers(0,8,8);samples.append([rho(gs[:,ix].mean(1),ys[:,ix].mean(1)),rho(-rs[:,ix].mean(1),ys[:,ix].mean(1))])
 out=dict(n_cells=len(summaries),cells=[s['cell']['id'] for s in summaries],G_gain=rho(gs.mean(1),ys.mean(1)),minus_R_gain=rho(-rs.mean(1),ys.mean(1)),seed_resamples=samples)
 for i,name in enumerate(['G_gain','minus_R_gain']):
  valid=[s[i] for s in samples if s[i] is not None];out[name+'_ci95']=np.quantile(valid,[.025,.975]).tolist() if valid else None
 return out

def make_report():
 E.freeze_check();summaries=[];seedrows=[];gates=json.loads((R/'results/preflight_gate.json').read_text()) if (R/'results/preflight_gate.json').exists() else {};events=json.loads((R/'results/stop_events.json').read_text()) if (R/'results/stop_events.json').exists() else []
 for cell in C['cells']:
  dest=R/'results/formal'/cell['id']
  if not (dest/'summary.json').exists():continue
  s=json.loads((dest/'summary.json').read_text());rows=[json.loads(line) for line in (dest/'rows.jsonl').read_text().splitlines()]
  for arm in s['arms']:
   for i,seed in enumerate(C['seeds']):
    sr=[r for r in rows if r['seed']==seed and r['arm']==arm];assert len(sr)==cell['tones']
    ce=float(np.mean([r['ce'] for r in sr]));acc=float(np.mean([r['accuracy'] for r in sr]));assert abs(ce-s['arms'][arm]['ce']['per_seed'][i])<1e-12
    seedrows.append(dict(cell=cell['id'],seed=seed,arm=arm,ce=ce,accuracy=acc,tones=cell['tones'],source=str((dest/'rows.jsonl').relative_to(R))))
  summaries.append(s)
 with (R/'results/per_seed.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=['cell','seed','arm','ce','accuracy','tones','source']);w.writeheader();w.writerows(seedrows)
 corr=correlation(summaries);E.dump(R/'results/correlations.json',corr)
 def ch(s,k):return s['channel'][k]['mean']
 def gain(s):return s['gain']['mean']
 def diff(s,k):return s['paired_differences'][k]['mean']
 def evidence(ss):return [f"results/formal/{s['cell']['id']}/summary.json" for s in ss]
 A0=[s for s in summaries if s['cell']['kind']=='two_cluster' and s['cell']['d']==.383];TDL=[s for s in summaries if s['cell']['kind']=='TDL'];CDL=[s for s in summaries if s['cell']['kind']=='CDL'];high=[s for s in summaries if ch(s,'R')>=.6];low=[s for s in summaries if ch(s,'R')<=.35 and ch(s,'P')>=.8];lap=[s for s in CDL if ch(s,'lap_score')>=.9*ch(s,'P')]
 dec={}
 def result(line,ss,complete,supported,detail):
  event=next((e for e in events if e.get('line')==line and e['action']=='close_falsified'),None)
  status='证伪线触发' if event else '未检验' if not complete else '在冻结范围内支持' if supported else '未决'
  dec[line]=dict(verdict=status,detail=detail,evidence=evidence(ss),first_stop=event)
 tdlvals=[(max(abs(diff(s,a+'_minus_scalar')) for a in ['procrustes_stat','polar_64','lap_stat']),diff(s,'wait_minus_CSI'),ch(s,'G')) for s in TDL if 'wait_minus_CSI' in s['paired_differences']]
 result('T2.1',TDL,len(tdlvals)==3,bool(tdlvals) and all(x[0]<=.02 and x[2]<=1e-6 for x in tdlvals) and min(x[1] for x in tdlvals)<=.05,dict(n_cells=len(TDL),max_abs_spatial_minus_scalar=max((x[0] for x in tdlvals),default=None),wait_minus_CSI=[x[1] for x in tdlvals],max_G=max((x[2] for x in tdlvals),default=None)))
 result('T2.2',high,len(summaries)==23 and bool(high),all(gain(s)<=.03 for s in high),dict(n_eligible=len(high),max_gain=max((gain(s) for s in high),default=None)))
 result('T2.3',low,len(summaries)==23 and bool(low),all(gain(s)>=.10 for s in low),dict(n_eligible=len(low),min_gain=min((gain(s) for s in low),default=None)))
 result('T2.4',summaries,len(summaries)==23 and corr is not None,corr is not None and corr['G_gain'] is not None and corr['G_gain']>=.7,dict(correlation={k:v for k,v in corr.items() if k not in ['seed_resamples','cells']} if corr else None))
 if len(summaries)==23 and corr and corr['G_gain'] is not None and corr['G_gain']<.5:
  dec['T2.4']['verdict']='证伪线触发';events.append(dict(line='T2.4',action='close_falsified',at='complete_23_cell_aggregate',value=corr['G_gain']))
 rule=[]
 for s in summaries:
  is_a=s['cell']['kind']=='two_cluster';candidates=['scalar_stat','procrustes_stat']+([] if is_a else ['wait']);selected='scalar_stat' if ch(s,'R')>=.5 else 'procrustes_stat' if ch(s,'G')>=.1 else 'scalar_stat' if is_a else 'wait'
  if any(a not in s['arms'] for a in candidates):rule.append(dict(cell=s['cell']['id'],available=False,selected=selected));continue
  ces={a:s['arms'][a]['ce']['mean'] for a in candidates};spread=max(ces.values())-min(ces.values());hit=ces[selected]<=min(ces.values())+1e-12
  rule.append(dict(cell=s['cell']['id'],available=True,selected=selected,ces=ces,spread=spread,eligible=bool(spread>.02),hit=bool(hit)))
 informative=[r for r in rule if r.get('eligible')];rate=sum(r['hit'] for r in informative)/len(informative) if informative else None
 complete=len(rule)==23 and all(r['available'] for r in rule) and bool(informative)
 result('T2.5',summaries,complete,rate is not None and rate>=.8,dict(n_eligible=len(informative),n_hits=sum(r['hit'] for r in informative),hit_rate=rate))
 if complete and rate<.6:dec['T2.5']['verdict']='证伪线触发';events.append(dict(line='T2.5',action='close_falsified',at='complete_23_cell_aggregate',value=rate))
 result('T2.6',lap,len(CDL)==6 and bool(lap),all(diff(s,'lap_minus_procrustes')<=.05 for s in lap),dict(n_eligible=len(lap),max_eligible_gap=max((diff(s,'lap_minus_procrustes') for s in lap),default=None),all_CDL=[dict(cell=s['cell']['id'],score=ch(s,'lap_score'),P=ch(s,'P'),score_over_P=s['lap_over_P'],lap_accuracy=s['arms']['lap_stat']['accuracy']['mean'],gap=diff(s,'lap_minus_procrustes')) for s in CDL]))
 result('T2.7',A0,len(A0)==7,all(abs(gain(s))<=.03 for s in A0),dict(n_cells=len(A0),max_abs_gain=max((abs(gain(s)) for s in A0),default=None),max_gain=max((gain(s) for s in A0),default=None)))
 E.dump(R/'results/decisions.json',dec);E.dump(R/'results/rule_selection.json',rule);E.dump(R/'results/aggregate_stop_events.json',events)
 with (R/'results/cells.csv').open('w') as f:
  fields=['cell','R','P','G','lambda_min_C00','separability_residual','lap_score','lap_over_P','gain','gain_ci_low','gain_ci_high','source']+[a+'_'+m for a in E.ARMS_B for m in ['ce','accuracy']]
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for s in summaries:
   r=dict(cell=s['cell']['id'],**{k:ch(s,k) for k in ['R','P','G','lambda_min_C00','separability_residual','lap_score']},lap_over_P=s['lap_over_P'],gain=gain(s),gain_ci_low=s['gain']['ci95'][0],gain_ci_high=s['gain']['ci95'][1],source=f"results/formal/{s['cell']['id']}/summary.json")
   for a,ms in s['arms'].items():
    for m in ['ce','accuracy']:r[a+'_'+m]=ms[m]['mean']
   w.writerow(r)
 def fmt(x):return 'NA' if x is None else f'{x:.6f}'
 md=['# EXP_T2 判定','',f'正式完成 {len(summaries)}/23 格；每完整格8个独立正式seed，B的8tone先在seed内平均。判定以冻结点估计阈值为准；20,000次配对bootstrap 95%区间及256次seed相关重采样仅描述，多重比较不调整。','', '|命题|判定|关键数字|证据|','|---|---|---|---|']
 for line,d in dec.items():
  detail=d['detail']
  if line=='T2.1':txt=f"TDL {detail['n_cells']}/3；最大|空间−标量|={fmt(detail['max_abs_spatial_minus_scalar'])}；wait−CSI={','.join(fmt(x) for x in detail['wait_minus_CSI'])}；max G={fmt(detail['max_G'])}"
  elif line=='T2.2':txt=f"R≥.6：{detail['n_eligible']}格，max gain={fmt(detail['max_gain'])}"
  elif line=='T2.3':txt=f"R≤.35、P≥.8：{detail['n_eligible']}格，min gain={fmt(detail['min_gain'])}"
  elif line=='T2.4':txt='无足够数据' if not corr else f"{corr['n_cells']}格：ρ(G,gain)={fmt(corr['G_gain'])}，ρ(−R,gain)={fmt(corr['minus_R_gain'])}；95%描述区间{corr['G_gain_ci95']}、{corr['minus_R_gain_ci95']}"
  elif line=='T2.5':txt=f"{detail['n_hits']}/{detail['n_eligible']} 命中，比例={fmt(detail['hit_rate'])}"
  elif line=='T2.6':txt=f"score≥.9P：{detail['n_eligible']}格；最大合格CE差={fmt(detail['max_eligible_gap'])}"
  else:txt=f".383七格完成{detail['n_cells']}；max|gain|={fmt(detail['max_abs_gain'])}，max gain={fmt(detail['max_gain'])}"
  if d.get('first_stop'):txt+=f"；首次触线 {d['first_stop']['cell']}（后续共享数据不重开此线）"
  paths='[decisions.json](results/decisions.json)、[cells.csv](results/cells.csv)'
  if d.get('first_stop'):
   p=f"results/formal/{d['first_stop']['cell']}/summary.json";paths+=f'、[首个触线格]({p})'
  md.append(f'|{line}|{d["verdict"]}|{txt}|{paths}|')
 md+=['','## 各格信道量与训练增益','', '所有下表数字来自各行链接的 summary.json；该文件含逐seed值、20,000次配对区间以及原始结果目录。CE/准确率全臂表见 [cells.csv](results/cells.csv)，逐seed结果见 [per_seed.csv](results/per_seed.csv)。','', '|格|R|P|G|λmin(C00)|非可分离残差|lap score|gain [95% CI]|','|---|---:|---:|---:|---:|---:|---:|---|']
 for s in summaries:
  cid=s['cell']['id'];ci=s['gain']['ci95'];md.append(f"|[{cid}](results/formal/{cid}/summary.json)|{ch(s,'R'):.6f}|{ch(s,'P'):.6f}|{ch(s,'G'):.6f}|{ch(s,'lambda_min_C00'):.3e}|{ch(s,'separability_residual'):.3e}|{ch(s,'lap_score'):.6f}|{gain(s):.6f} [{ci[0]:.6f}, {ci[1]:.6f}]|")
 md+=['','## CDL零反馈置换','', '|格|score/P|lap准确率|CE(lap)−CE(procrustes)|','|---|---:|---:|---:|']
 for s in CDL:md.append(f"|[{s['cell']['id']}](results/formal/{s['cell']['id']}/summary.json)|{s['lap_over_P']:.6f}|{s['arms']['lap_stat']['accuracy']['mean']:.6f}|{diff(s,'lap_minus_procrustes'):.6f}|")
 md+=['','## 预检、停止与不确定事项','', '- [预检门控](results/preflight_gate.json)：独立8seed、全部臂可运行且CSI平均准确率≥90%才准入。正式与预检种子分离；未换seed，未扩网格，未加预算。', '- [逐格停止事件](results/stop_events.json)记录第一次触线；后续共享计算仅供其他仍开放命题及规定的全臂表。全23格聚合事件见[aggregate_stop_events.json](results/aggregate_stop_events.json)。', '- B的lap_stat沿用G42公开常数L归一化，实现零导频、零数字反馈；B其他物理臂沿用G53的16bit范数反馈。该差异在计算前冻结，故T2.6的落后不能单独归因于置换表达能力。A全部物理臂统一常数L。', '- procrustes_stat是C10的极因子；polar_64是估计C10hat C00reg^-1的极因子，两者不是同一个总体目标。', '- T2.5按候选臂最小CE计命中；三臂情况下只胜过其中一臂不算成功。该歧义在SPEC冻结前作严格解释。', '- TDL零点C10接近浮点零，归一化残差以及极因子不应解读为稳定方向；G、R、P保留原数值，lap score/P在P≤1e−14时不报告。', '- “精确统计”依赖给定角谱与运动知识，不等于现场无需先验；CDL是来源的单共极化、每例独立初相模型，未验证连续轨迹/硬件/吞吐。种子查重只覆盖历史配置，不能证明未记载随机流不存在。', '- 独立模型末态复算与冻结/来源核验见[AUDIT.json](AUDIT.json)；进程及资源回收见[RECLAMATION.json](RECLAMATION.json)。']
 missing=[c['id'] for c in C['cells'] if c['id'] not in [s['cell']['id'] for s in summaries]]
 md+=['',f'未完成/未准入格：{", ".join(missing) if missing else "无"}。缺格不用于支持全称命题。']
 if any(s['missing'] for s in summaries):md+=['存在wait不可用，详见各格summary.json的missing字段；未扩搜索区间。']
 md+=['','## 本轮自然引出的后续可检验命题','', '以下仅提出，未在本轮增加实验。']
 if dec['T2.5']['verdict']=='证伪线触发' or dec['T2.4']['verdict']=='证伪线触发':
  md+=['1. 在固定接收秩与统一回传归一化的新独立网格中，加入C00最小特征值的预注册三变量规则，能比本轮(R,G)规则提高至少10个百分点命中率。证伪线：独立测试格提升≤0个百分点；规则必须在新测试前冻结。']
 else:md+=['1. 本轮(R,G)规则在相同网格的新8个独立seed中仍达到80%命中率。证伪线：命中率<60%，不得重调阈值。']
 md+=['2. 在CDL六格中将lap与procrustes都改为G42常数L归一化后，满足score≥.9P的格CE差≤.05。证伪线：任一合格格差>.10；无合格格记未检验。', '3. 在本轮R≤.35且P≥.8的格，用独立8seed重验空间增益≥.10 CE。证伪线：任一合格格gain<.05；冻结原网格和预算，不扩网格。','']
 (R/'VERDICT.md').write_text('\n'.join(md));print(json.dumps({k:v['verdict'] for k,v in dec.items()},ensure_ascii=False));return dec
if __name__=='__main__':make_report()
