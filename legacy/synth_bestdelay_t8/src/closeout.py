"""Record resource reclamation, check delivery links, inventory retained artifacts."""
import os,sys,json,hashlib,datetime,re
from pathlib import Path
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parents[1]
start=datetime.datetime.fromisoformat('2026-10-25T02:05:00+00:00');finished=datetime.datetime.now(datetime.timezone.utc)
proc=[]
for p in sorted(R.glob('**/experiment_exit.json')):
 row=json.loads(p.read_text());pid=row['pid']
 try:os.kill(pid,0);alive=True
 except ProcessLookupError:alive=False
 proc.append(dict(exit_record=str(p.relative_to(R)),pid=pid,alive=alive,exit_code=row['exit_code']))
assert not any(p['alive'] for p in proc),proc
for file in ['SPEC.md','VERDICT.md','SESSION_START.md','freeze.json','REPRODUCE.md','results/independent_audit.json','results/completion.json','results/decisions.json']:
 assert (R/file).is_file(),file
reclamation=dict(finished_utc=finished.isoformat(),overall_elapsed_s=(finished-start).total_seconds(),six_hour_limit_respected=(finished-start).total_seconds()<21600,owned_experiment_processes=proc,experiment_tool_session=67732,audit_tool_session=94151,tool_sessions_reaped=True,remote_nodes_used=False,other_models_or_sessions_called=False,skill_files_accessed=False,forbidden_directory_accessed=False,temporary_services_started=[],files_deleted=[],failed_attempts_retained=['revisions/attempt1','revisions/attempt2','revisions/report_attempt1','revisions/report_attempt2'],raw_data_retained=True,source_hashes_unchanged=json.loads((R/'SOURCE_HASHES.json').read_text())==json.loads((R/'SOURCE_HASHES_AFTER.json').read_text()))
(R/'RECLAMATION.json').write_text(json.dumps(reclamation,indent=2,ensure_ascii=False))
for target in re.findall(r'\]\(([^)]+)\)',(R/'VERDICT.md').read_text()):assert (R/target).exists(),target
summaries=[json.loads(p.read_text()) for p in (R/'results/formal').glob('*/summary.json')];assert len(summaries)==12
cd=[s for s in summaries if s['cell']['kind']=='CDL'];b1=[s for s in summaries if s['cell']['kind']=='B1']
assert all(s['paired_differences']['wait_phase_minus_wait_ce']['mean']<=.005 for s in cd)
assert sum(s['procrustes_minus_best_wait']['mean']<0 for s in cd)==5
assert all(s['paired_differences']['procrustes_stat_fixed_minus_lap_stat_ce']['mean']<=.003 for s in b1)
q=[s for s in cd if s['qualifies_T84']];assert len(q)==5 and all(s['paired_differences']['lap_stat_minus_procrustes_stat_fixed_ce']['mean']>=.1 for s in q)
manifest={};total=0
for p in sorted(R.rglob('*')):
 if not p.is_file() or p.name=='ARTIFACT_MANIFEST.json':continue
 assert not p.is_symlink()
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 size=p.stat().st_size;total+=size;manifest[str(p.relative_to(R))]=dict(bytes=size,sha256=h.hexdigest())
(R/'ARTIFACT_MANIFEST.json').write_text(json.dumps(dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),file_count=len(manifest),total_bytes=total,files=manifest),indent=2))
print(json.dumps(dict(complete=True,artifacts=len(manifest),bytes=total,reclamation=reclamation),ensure_ascii=False,indent=2))
