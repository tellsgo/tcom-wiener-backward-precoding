from pathlib import Path
import json,shutil,hashlib,secrets,ast,datetime
R=Path(__file__).resolve().parents[1]
s=(R/'sources/standard.txt').read_text();C=json.loads((R/'sources/g53_config.json').read_text())
profiles={};tdls={}
for name,num,count,spread,xpr in [('A',1,23,[5,11,3,3],10),('B',2,23,[10,22,3,7],8),('C',3,24,[2,15,3,7],7)]:
 a=s.index(f'Table 7.7.1-{num}. CDL-{name}');b=s.index('Per-Cluster Parameters',a)
 rows=[]
 for line in s[a:b].splitlines():
  t=line.split()
  if len(t)==7 and t[0].isdigit(): rows.append([float(v) for v in t])
 assert len(rows)==count
 profiles[name]=dict(table=rows,spreads=spread,xpr_db=xpr)
 a=s.index(f'Table 7.7.2-{num}. TDL-{name}');b=s.index(f'Table 7.7.2-{num+1}.',a)
 rows=[]
 for line in s[a:b].splitlines():
  t=line.split()
  if len(t)==4 and t[0].isdigit() and t[-1]=='Rayleigh': rows.append([float(v) for v in t[:3]])
 assert len(rows)==count
 tdls[name]=dict(delays=[r[1] for r in rows],power_db=[r[2] for r in rows])
ids=[secrets.randbits(60) for _ in range(18)]
assert len(set(ids))==18
C.update(profiles=profiles,tdls=tdls,seeds=ids[:8],preflight_seeds=ids[8:16],audit_seed=ids[16],bootstrap_seed=ids[17],a_angles_per_cluster=401,wall_deadline='2026-10-19T14:19:00+08:00')
C['cells']=[dict(id=f'A_d{d}_a{a}',kind='two_cluster',d=d,angle=a,tones=1,nr=3,namespace=100+a) for d in [.383,1.] for a in [0,10,20,30,36,45,60]]+[dict(id=f'CDL_{p}_{v}',kind='CDL',profile=p,speed=v,tones=8,nr=4,namespace='ABC'.index(p)+1) for p in 'ABC' for v in [3,30]]+[dict(id=f'TDL_{p}',kind='TDL',profile=p,tones=8,nr=4,namespace=10+'ABC'.index(p)) for p in 'ABC']
(R/'configs/config.json').write_text(json.dumps(C,indent=2))
for name in ['g53','g41']:
 x=(R/f'sources/{name}_experiment.py').read_text()
 if name=='g53':
  x=x.replace("{'A':1,'C':3}","{'A':1,'B':2,'C':3}")
  x=x.replace("np.einsum('nr,jr->nj',z,g['kernel'],optimize=False)","(z @ g['kernel'].T)")
 (R/f'src/{name}.py').write_text(x)
shutil.copyfile(R/'sources/primitives.py',R/'src/primitives.py')
# Seed audit scope: every historical run's configuration, not huge per-sample archives.
base=Path('$WORK/2026-10-15/physical-bp-phase-verify/runs');scanned=[];hits=[]
for run in base.iterdir():
 p=run/'configs/config.json'
 if not p.is_file() or p.is_symlink(): continue
 text=p.read_text();scanned.append(str(p))
 for v in ids:
  if str(v) in text: hits.append(dict(path=str(p),seed=v))
assert not hits
(R/'SEED_AUDIT.json').write_text(json.dumps(dict(ids=ids,hits=hits,scanned=scanned,scope='Historical configs only; new 60-bit entropy seeds; cannot prove absence from unrecorded streams.'),indent=2))
print('setup complete',len(C['cells']))
