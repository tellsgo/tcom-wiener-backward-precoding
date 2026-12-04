import json,numpy as np,experiment as E
out={}
for cell in E.C['cells']:
    cid=cell['id'];ref=[json.loads(l) for l in open(E.R/'results'/'ref'/cid/'rows.jsonl')];new=[json.loads(l) for l in open(E.R/'results'/'wiener'/cid/'rows.jsonl')]
    rows=ref+new;seeds=E.C['seeds'];arms=sorted(set(r['arm'] for r in rows))
    acc={a:np.array([np.mean([r['accuracy'] for r in rows if r['seed']==s and r['arm']==a]) for s in seeds]) for a in arms if all(any(r['seed']==s and r['arm']==a for r in rows) for s in seeds)}
    ce={a:np.array([np.mean([r['ce'] for r in rows if r['seed']==s and r['arm']==a]) for s in seeds]) for a in acc}
    Q=[];Rr=[];Pp=[]
    for s in seeds:
        g=E.geometry(cell,s);c00,c10=g['rs'],g['rt'];n=len(c00);tr=np.trace(c00).real
        Q.append(np.sqrt(np.trace(c10.conj().T@np.linalg.solve(c00+0.0009*np.eye(n),c10)).real/tr));Rr.append(abs(np.trace(c10))/tr);Pp.append(np.linalg.svd(c10,compute_uv=False).sum()/tr)
    d=ce['wiener_stat']-ce['procrustes_stat']
    out[cid]=dict(R=float(np.mean(Rr)),P=float(np.mean(Pp)),Q=float(np.mean(Q)),acc={a:float(v.mean()) for a,v in acc.items()},ce={a:float(v.mean()) for a,v in ce.items()},wien_minus_unit_ce=float(d.mean()),wien_better_seeds=int((d<0).sum()))
    a=out[cid]['acc'];print(f"{cid:14s} R {out[cid]['R']:.3f} P {out[cid]['P']:.3f} Q {out[cid]['Q']:.3f} | S0 {a.get('S0',0)*100:5.1f} ph {a['scalar_stat']*100:5.1f} U {a['procrustes_stat']*100:5.1f} W {a['wiener_stat']*100:5.1f} perm {a['lap_stat']*100:5.1f} wait {a.get('wait',float('nan'))*100:5.1f} CSI {a['CSI']*100:5.1f} | dCE {d.mean():+.4f} ({(d<0).sum()}/8)")
json.dump(out,open(E.R/'results'/'wiener_summary.json','w'),indent=1)
