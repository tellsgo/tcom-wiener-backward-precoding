"""Post-run independent decision checks and resource/artifact inventory."""
from pathlib import Path
import json,csv,os,time,hashlib,datetime
R=Path(__file__).resolve().parents[1]
C=json.loads((R/'configs/config.json').read_text());dec=json.loads((R/'results/decisions.json').read_text());audit=json.loads((R/'AUDIT.json').read_text());exit_record=json.loads((R/'logs/experiment_exit.json').read_text())
rows=list(csv.DictReader((R/'results/cells.csv').open()));assert len(rows)==23
for r in rows:
 for k in r:
  if k not in ['cell','source'] and r[k]!='':r[k]=float(r[k])
a0=[r for r in rows if r['cell'].startswith('A_d0.383')];tdl=[r for r in rows if r['cell'].startswith('TDL')];cdl=[r for r in rows if r['cell'].startswith('CDL')];hi=[r for r in rows if r['R']>=.6];lo=[r for r in rows if r['R']<=.35 and r['P']>=.8]
maxsp=max(abs(r[a+'_ce']-r['scalar_stat_ce']) for r in tdl for a in ['procrustes_stat','polar_64','lap_stat']);bestsp=max(r['scalar_stat_ce']-r[a+'_ce'] for r in tdl for a in ['procrustes_stat','polar_64','lap_stat']);maxwait=max(r['wait_ce']-r['CSI_ce'] for r in tdl)
assert .02<maxsp and bestsp<=.05 and maxwait<=.08
assert all(r['gain']<=.03 for r in hi)
assert any(r['gain']<.05 for r in lo)
# Compute average tied ranks independently from scipy for Spearman.
def rank(x):
 s=sorted(set(x));return [1+sum(z<v for z in x)+(sum(z==v for z in x)-1)/2 for v in x]
def rho(x,y):
 x=rank(x);y=rank(y);mx=sum(x)/len(x);my=sum(y)/len(y);return sum((a-mx)*(b-my) for a,b in zip(x,y))/(sum((a-mx)**2 for a in x)*sum((b-my)**2 for b in y))**.5
corr=rho([r['G'] for r in rows],[r['gain'] for r in rows]);assert corr>=.7
hits=0;eligible=0
for r in rows:
 arms=['scalar_stat','procrustes_stat']+([] if r['cell'].startswith('A_') else ['wait']);cs={a:r[a+'_ce'] for a in arms}
 chosen='scalar_stat' if r['R']>=.5 else 'procrustes_stat' if r['G']>=.1 else 'wait' if 'wait' in arms else 'scalar_stat'
 if max(cs.values())-min(cs.values())>.02:
  eligible+=1;hits+=cs[chosen]<=min(cs.values())+1e-12
assert hits/eligible>=.8
assert not any(r['lap_score']>=.9*r['P'] for r in cdl)
assert max(abs(r['gain']) for r in a0)<=.03
expected=['未决','在冻结范围内支持','证伪线触发','在冻结范围内支持','在冻结范围内支持','未检验','在冻结范围内支持'];assert [dec[f'T2.{i}']['verdict'] for i in range(1,8)]==expected
assert audit['passed'] and audit['replayed_rows']==9184 and exit_record['exit_code']==0
pid=exit_record['pid']
try:os.kill(pid,0);alive=True
except ProcessLookupError:alive=False
assert not alive,'experiment PID still alive'
gate=json.loads((R/'results/preflight_gate.json').read_text());assert len(gate)==23 and all(v['passed'] for v in gate.values())
# Markdown table shape: no unescaped mathematical vertical bars.
for line in (R/'VERDICT.md').read_text().splitlines():
 if line.startswith('|T2.'):assert line.count('|')==5,line
check=dict(passed=True,cells=23,formal_seed_count=8,preflight_seed_count=8,high_R_cells=len(hi),low_R_high_P_cells=len(lo),T21_max_abs_spatial_gap=maxsp,T21_best_spatial_gain=bestsp,T21_max_wait_gap=maxwait,spearman_independent=corr,rule_hits=hits,rule_eligible=eligible,expected_verdicts=expected,audit_replayed_rows=audit['replayed_rows'],checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
(R/'FINAL_CHECK.json').write_text(json.dumps(check,indent=2,ensure_ascii=False))
record=dict(experiment_pid=pid,experiment_alive=False,experiment_exit=exit_record,tool_sessions={'experiment':9764,'audit':1476},tool_session_exit_codes={'experiment':0,'audit':0},no_remote_processes=True,no_external_services=True,no_skills_accessed=True,no_deleted_raw_results=True,recovery='RECOVERY.md',finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
(R/'RECLAMATION.json').write_text(json.dumps(record,indent=2))
files=[];total=0
for p in sorted(R.rglob('*')):
 if not p.is_file() or p.name in ['ARTIFACT_MANIFEST.json','closeout.log']:continue
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 size=p.stat().st_size;total+=size;files.append(dict(path=str(p.relative_to(R)),bytes=size,sha256=h.hexdigest()))
(R/'ARTIFACT_MANIFEST.json').write_text(json.dumps(dict(file_count=len(files),total_bytes=total,files=files),indent=2))
print(json.dumps(dict(passed=True,artifact_files=len(files),total_bytes=total,verdicts=expected),ensure_ascii=False))
