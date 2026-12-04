import json,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];groups={}
for p in (R/'logs').glob('progress_n*_*.json'):
 d=json.loads(p.read_text());groups.setdefault(d['cell'],[]).append(d)
for cell,v in groups.items():
 if min(x['completed'] for x in v)<v[0]['total']:
  actual=[]
  for x in v:
   starts=[int(p.name.split('_chunk')[1][:-4]) for p in (R/'results'/cell/'exhaustive').glob(f"s{x['seed']}_chunk*.npz") if p.name.split('_chunk')[1][:-4].isdigit()]
   actual.append(min(x['total'],max(starts)+128) if starts else 0)
  print(cell,'seeds',len(v),'saved candidates',min(actual),max(actual),'/',v[0]['total'])
p=R/'results/correlations.json'
if p.exists():print('complete rho',[(c['n'],c['angle'],round(c['spearman'],8)) for c in json.loads(p.read_text())])
print('failures',[p.name for p in (R/'logs').glob('*failure.json')])
for f in ['accelerated_exit','finalizer_exit']:
 p=R/f'logs/{f}.json'
 if p.exists():print(f,p.read_text())
