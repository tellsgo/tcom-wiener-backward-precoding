# -*- coding: utf-8 -*-
"""Local closeout after the owned experiment exits; no model/session calls."""
import os,sys,json,time,subprocess,hashlib,datetime,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False))
try:
 dump(R/'logs/closeout_recovery_job.json',dict(pid=os.getpid(),start=time.time()))
 while not (R/'logs/accelerated_exit.json').exists():time.sleep(10)
 exitrec=json.loads((R/'logs/accelerated_exit.json').read_text());assert exitrec['exit_code']==0,exitrec
 time.sleep(2)
 assert json.loads((R/'logs/audit_final_exit.json').read_text())['exit_code']==0
 assert json.loads((R/'logs/report_v2_exit.json').read_text())['exit_code']==0
 jobs={}
 for name in ['precheck','formal','parallel','accelerated']:
  jobs[name]=dict(job=json.loads((R/f'logs/{name}_job.json').read_text()),exit=json.loads((R/f'logs/{name}_exit.json').read_text()))
 groups={v['job']['pid'] for v in jobs.values()};live=[]
 ps=subprocess.check_output(['ps','-A','-o','pid=,pgid=,command='],text=True)
 for line in ps.splitlines():
  parts=line.strip().split(None,2)
  if len(parts)==3 and int(parts[1]) in groups:live.append(dict(pid=int(parts[0]),pgid=int(parts[1]),command=parts[2]))
 assert not live,live
 dump(R/'RECLAMATION.json',dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),owned_jobs=jobs,owned_experiment_process_groups_empty=True,remaining_workers=live,controlled_interruptions=['formal SIGTERM to preserve checkpoints and enable seed parallelism','parallel SIGTERM to preserve checkpoints and enable validated double-precision contraction optimization'],automatic_retries=False,report_render_recovery=dict(initial_failed_source="src/report.py",initial_failed_log="logs/report.log",initial_closeout_failure="logs/finalizer_exit.json",revision="logs/report_revision.json",successful_source="src/report_v2.py",successful_exit="logs/report_v2_exit.json",training_reexecuted=False,independent_audit_reexecuted=False),deleted_artifacts=[],skill_access=False,external_models_or_sessions=False))
 (R/'RECLAMATION.md').write_text('本轮预检正常退出；串行正式与首次并行进程分别以SIGTERM受控交接，原日志、退出码和全部检查点保留；最终加速并行进程正常退出。独立核验exit 0；报告首次执行遇到UTF-8读取报错，原文件整体可解码，底层原因未定。保留失败源码/日志后，仅声明UTF-8并拆分长列表的报告v2运行exit 0，未重跑实验或独立核验。所有本轮实验进程组、工作进程已退出，无外部会话/模型/skill访问，无删除原始结果。详见RECLAMATION.json。\n')
 # Exclude the actively written closeout log and self-referential manifests.
 excluded={'ARTIFACT_MANIFEST.json','logs/closeout_recovery.log','logs/closeout_recovery_exit.json'}
 artifacts={}
 for dp,ds,fs in os.walk(R):
  ds[:]=sorted(d for d in ds if not (Path(dp)/d).is_symlink())
  for name in sorted(fs):
   p=Path(dp)/name;rel=str(p.relative_to(R))
   if rel in excluded or p.is_symlink():continue
   h=hashlib.sha256()
   with p.open('rb') as f:
    while True:
     b=f.read(1024*1024)
     if not b:break
     h.update(b)
   artifacts[rel]=dict(bytes=p.stat().st_size,sha256=h.hexdigest())
 dump(R/'ARTIFACT_MANIFEST.json',dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=artifacts,excluded=sorted(excluded)))
 dump(R/'logs/closeout_recovery_exit.json',dict(exit_code=0,ended=time.time(),artifacts=len(artifacts)))
 print('CLOSEOUT COMPLETE '+str(R/'VERDICT.md'),flush=True)
except BaseException:
 dump(R/'logs/closeout_recovery_exit.json',dict(exit_code=1,ended=time.time(),traceback=traceback.format_exc()));raise
