import json,itertools
import numpy as np
from common import C,R,dump

def paired(x):
    x=np.array(x,float);ix=np.random.default_rng(C['bootstrap_seed']).integers(0,len(x),(20000,len(x)))
    return dict(mean=float(x.mean()),ci95=np.quantile(x[ix].mean(1),[.025,.975]).tolist(),per_seed=x.tolist())
def summarize():
    allcells={};dec={f'T5.{i}':dict(verdict='未检验',reason='预检未通过或正式四种子未齐') for i in range(1,6)}
    for cell in C['cells']:
        arrays={};sources={};epochs={}
        for arm in C['arms']:
            ps=[R/'results/formal'/f'{cell}_{s}_{arm}.json' for s in C['seeds']]
            if all(p.exists() for p in ps):
                rs=[json.loads(p.read_text()) for p in ps];arrays[arm]=np.array([r['final_acc']*100 for r in rs]);sources[arm]=[str(p.relative_to(R)) for p in ps]
                epochs[arm]=dict(epoch80=[r['epoch80'] for r in rs],epoch90=[r['epoch90'] for r in rs])
        if len(arrays)!=5:continue
        means={k:float(v.mean()) for k,v in arrays.items()};diff={a+' minus '+b:paired(arrays[a]-arrays[b]) for a,b in itertools.combinations(C['arms'],2)}
        st=[json.loads((R/'results/banks'/f'{cell}_{s}_stats.json').read_text())['summary'] for s in C['seeds']]
        r=float(np.mean([s['R'] for s in st]));p=float(np.mean([s['P'] for s in st]));selected='phase_stat' if r>=.5 else 'unitary_stat' if p-r>=.1 else 'wait'
        gap=max(means[a] for a in ['phase_stat','unitary_stat','wait'])-means[selected]
        allcells[cell]=dict(means=means,differences_pp=diff,sources=sources,epochs=epochs,R=r,P=p,selected=selected,selection_gap_pp=gap,rule_success=bool(gap<=.5+1e-10))
        m=means
        if cell=='TDL':
            v=[m[a] for a in ['none','phase_stat','unitary_stat']]
            support=max(v)-min(v)<=3+1e-10 and all(m['CSI']-x>=15-1e-10 for x in v) and abs(m['wait']-m['CSI'])<=2+1e-10
            fail=m['phase_stat']-m['none']>=5-1e-10 or m['unitary_stat']-m['none']>=5-1e-10 or abs(m['none']-m['CSI'])<5-1e-10 or m['CSI']-m['wait']>5+1e-10
            key='T5.1'
        elif cell=='CDL_A_3':
            support=abs(m['unitary_stat']-m['CSI'])<=1.5+1e-10 and m['unitary_stat']-m['phase_stat']>=5-1e-10
            fail=m['CSI']-m['unitary_stat']>3+1e-10 or abs(m['phase_stat']-m['unitary_stat'])<1-1e-10;key='T5.2'
        else:
            support=abs(m['phase_stat']-m['unitary_stat'])<=1.5+1e-10;fail=m['unitary_stat']-m['phase_stat']>3+1e-10;key='T5.3'
        dec[key]=dict(verdict='触发证伪线' if fail else '本固定实验支持' if support else '未获支持（未触发证伪线）',cell=cell,means=m)
    if len(allcells)==3:
        count=sum(x['rule_success'] for x in allcells.values());dec['T5.4']=dict(verdict='本固定实验支持' if count>=2 else '触发证伪线',success_cells=count)
    cdls={k:v for k,v in allcells.items() if k!='TDL'}
    if cdls:
        gaps={k:v['means']['wait']-v['means']['unitary_stat'] for k,v in cdls.items()}
        if any(v>1+1e-10 for v in gaps.values()):dec['T5.5']=dict(verdict='触发证伪线',wait_minus_unitary_pp=gaps)
        elif len(cdls)==2:dec['T5.5']=dict(verdict='本固定实验支持' if all(v<0 for v in gaps.values()) else '未获支持（未触发证伪线）',wait_minus_unitary_pp=gaps)
    result=dict(cells=allcells,decisions=dec);dump(R/'results/summary.json',result);return result

def render():
    s=summarize();gatep=R/'results/preflight_gate.json';gate=json.loads(gatep.read_text()) if gatep.exists() else {}
    lines=['# EXP_T5 判定','','正式判定基于固定四种子最后 epoch 的平均测试准确率。预检不纳入正式分析。','', '| 命题 | 判定 | 关键数字和证据 |','|---|---|---|']
    for k,d in s['decisions'].items():
        ev=json.dumps({x:y for x,y in d.items() if x!='verdict'},ensure_ascii=False)
        lines.append(f'| {k} | {d["verdict"]} | {ev}；[汇总](results/summary.json)、[预检门槛](results/preflight_gate.json) |')
    lines+=['','## 预检记录','',json.dumps(gate,ensure_ascii=False,indent=2),'','## 正式逐格结果','']
    for cell,x in s['cells'].items():
        lines += [f'### {cell}',f'R={x["R"]:.6f}，P={x["P"]:.6f}；规则选 {x["selected"]}，落后最优候选 {x["selection_gap_pp"]:.3f} pp。统计来源：results/banks/{cell}_<seed>_stats.json。','', '| 臂 | 最终准确率均值 (%) | 达到80% epoch（4种子） | 达到90% epoch（4种子） |','|---|---:|---|---|']
        for arm,m in x['means'].items():
            ep=x['epochs'][arm];lines.append(f'| {arm} | {m:.3f} | {ep["epoch80"]} | {ep["epoch90"]} |')
        lines+=['','None 表示40 epoch内未达到。逐种子原始数据与来源见 results/summary.json 的 sources 字段。','', '| 配对差 (pp) | 均值 | 描述性95% CI |','|---|---:|---|']
        for pair,d in x['differences_pp'].items():lines.append(f'| {pair} | {d["mean"]:.3f} | [{d["ci95"][0]:.3f}, {d["ci95"][1]:.3f}] |')
    lines+=['','## 统计限制与不确定事项','','- 20,000次配对bootstrap，95%区间为描述性；多重比较不调整。不足四个正式种子不计算正式判定。', '- 预检失败时不能将其解释成 T5.1–T5.5 被证伪；正式格均标未检验。','- 角耦合按每种子固定、相位/位置每100 updates重抽；TDL未指定步进速度，沿用原管线1m/s。详见冻结 SPEC.md。','- T5.4 用格内平均R/P选择固定臂；并未训练额外自适应切换策略。','- CUDA浮点运算可能有硬件数值非确定性；随机流与初始化哈希用于核查配对。','- 节点原指定venv路径不存在；实际环境与托管路径见 logs/environment.json 和 HOSTING.md。','','## 后续可检验命题','','1. 若预检存在CSI低于85%，先独立复验固定4×4链路的CSI门槛是否稳定成立；证伪线：新的预注册两个种子中任一40 epoch最终测试准确率低于85%。该复验本轮不执行。','2. 比较MMSE合并前梯度统计与原始C10极因子的匹配：预注册“合并后有效梯度相关性与训练差值同向”；证伪线：至少两个固定格中相关性排序与最终准确率排序反向。该分析本轮不扩展执行。']
    (R/'VERDICT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':render()
