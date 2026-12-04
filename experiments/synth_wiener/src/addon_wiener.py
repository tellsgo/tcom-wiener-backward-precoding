"""2026-11-20 add-on to frozen EXP_T2: Wiener precoder M ∝ (C00 + s2 I)^{-1} C10, spectral norm 1, s2 = 0.0009
(backward noise variance per antenna, 30.5 dB). Same geometry, world and training code as EXP_T2.
Determinism check: retrain procrustes_stat for the first seed, tone 0, and compare with the stored row (tolerance 1e-9: different numpy build on gpu-host-1)."""
import sys,json,time,numpy as np
import experiment as E
S2=0.0009
out=E.R/'results'/'wiener';out.mkdir(parents=True,exist_ok=True)
cells=[c for c in E.C['cells'] if len(sys.argv)<2 or c['id'] in sys.argv[1:]]
for cell in cells:
    dest=out/cell['id'];dest.mkdir(exist_ok=True);f=open(dest/'rows.jsonl','w')
    ref=[json.loads(l) for l in open(E.R/'results'/'ref'/cell['id']/'rows.jsonl')]
    for i,seed in enumerate(E.C['seeds']):
        t=time.time();g=E.geometry(cell,seed);info,mats=E.channel_info(g);d=E.world(cell,seed,g)
        c00,c10=g['rs'],g['rt'];n=len(c00)
        w=np.linalg.solve(c00+S2*np.eye(n),c10);nw=np.linalg.norm(w,2);M=w/nw if nw>1e-14 else np.eye(n)
        if i==0:
            r=E.train(d,0,seed,cell,'procrustes_stat',mats['procrustes_stat'])
            o=[x for x in ref if x['seed']==seed and x['tone']==0 and x['arm']=='procrustes_stat'][0]
            assert abs(r['ce']-o['ce'])<1e-9 and abs(r['accuracy']-o['accuracy'])<1e-9,(cell['id'],r['ce'],o['ce'])
        for k in range(cell['tones']):
            r=E.train(d,k,seed,cell,'wiener_stat',M)
            for key in ['final_W_real','final_W_imag','final_w','trace']: r.pop(key,None)
            f.write(json.dumps(dict(r,lambda_min_C00=info['lambda_min_C00']))+'\n');f.flush()
        print(json.dumps(dict(cell=cell['id'],seed=seed,s=round(time.time()-t,1))),flush=True)
    f.close()
print('all done; determinism check passed for',len(cells),'cells',flush=True)
