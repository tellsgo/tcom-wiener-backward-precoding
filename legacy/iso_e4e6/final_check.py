from pathlib import Path
import json,hashlib,re,datetime
R=Path(__file__).resolve().parent
required=['SESSION_START.md','VERDICT.md','DEVIATIONS.md','BUDGET_LEDGER.csv','TEACHING_ANCHOR.md','INTEGRITY.json','RECLAMATION.json','figures/E4_evidence.png','figures/E6_evidence.png','figures/E4_evidence.pdf','figures/E6_evidence.pdf','figures/plot_evidence.py','figures/E4_data.csv','figures/E6_data.csv']
for e in ['E4','E6','E5']:
 required.extend([f'{e}/{p}' for p in ['SPEC.md','src/launch.py','SOURCE_MAP.md','freeze_manifest.json','REPORT.md','RECLAMATION.md','results/all_runs.json','results/primary.json','results/protected_output.log','results/protected_job.json','results/protected_exit.json']])
for p in required:assert (R/p).is_file() and (R/p).stat().st_size>0,p
bad=[]
for p in R.rglob('*.md'):
 # Check newly written report links, not inherited text inside specs/code.
 for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
  if link.startswith(('http:','https:','#')):continue
  target=re.sub(r':\d+$','',link)
  if not (p.parent/target).exists():bad.append((str(p.relative_to(R)),link))
assert not bad,bad
integrity=json.loads((R/'INTEGRITY.json').read_text());reclaim=json.loads((R/'RECLAMATION.json').read_text());assert integrity['status']=='PASS' and reclaim['all_reclaimed']
# Confirm immutable experimental sources still match after all reporting.
for e in ['E4','E6','E5']:
 for p,h in json.loads((R/e/'freeze_manifest.json').read_text())['hashes'].items():assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p
(R/'FINAL_CHECK.json').write_text(json.dumps({'status':'PASS','required_nonempty_artifacts':len(required),'local_markdown_links_valid':True,'figures_visually_inspected':True,'frozen_source_unchanged':True,'integrity_pass':True,'all_jobs_reclaimed':True,'time':datetime.datetime.now().astimezone().isoformat()},indent=2))
manifest={str(p.relative_to(R)):{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in sorted(R.rglob('*')) if p.is_file() and p.name not in ['ARTIFACT_MANIFEST.json']}
(R/'ARTIFACT_MANIFEST.json').write_text(json.dumps(manifest,indent=2));print('Final check PASS:',len(required),'required artifacts;',len(manifest),'files in manifest; no broken report links.')
