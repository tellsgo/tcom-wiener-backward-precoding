import pathlib,json,subprocess,hashlib,time,platform,os
R=pathlib.Path(__file__).resolve().parent
jobs={'phase-v1-234100':('V1','runtime.json'),'phase-v2-234100':('V2','runtime.json'),'phase-v3-234100':('V3','runtime.json'),'phase-v3msg-234100':('V3','message_runtime.json'),'phase-v4-234100':('V4','runtime.json'),'phase-v5-234100':('V5','runtime.json')}
allrows=[]
for name,(v,runtime) in jobs.items():
 d=R/'infra/task_state'/name;p=R/v;meta=json.loads((p/'results'/runtime).read_text());ex=json.loads((d/'exit.json').read_text());assert ex['exit_code']==0
 st=subprocess.run(['/usr/bin/python3',str(R/'infra/gtask.py'),'status',name],text=True,capture_output=True);assert st.returncode==0
 sess=subprocess.run(['/opt/homebrew/bin/tmux','-S',str(R/'infra/tasks.sock'),'has-session','-t','='+name],text=True,capture_output=True)
 ps=subprocess.run(['/bin/ps','-p',str(meta['pid']),'-o','pid=,ppid=,command='],text=True,capture_output=True)
 child=subprocess.run(['/bin/ps','-axo','pid=,ppid=,command='],text=True,capture_output=True)
 descendants=[l for l in child.stdout.splitlines() if len(l.split())>=2 and l.split()[1]==str(meta['pid'])]
 row={'task':name,'experiment':v,'host':meta['host'],'result_directory':str(p),'runtime':meta,'exit':ex,'dedicated_session_absent':sess.returncode!=0,'pid_absent':not ps.stdout.strip(),'pid_observation':ps.stdout.strip(),'direct_children':descendants,'job':json.loads((d/'job.json').read_text()),'status_readback':json.loads(st.stdout)}
 assert row['dedicated_session_absent'] and row['pid_absent'] and not descendants
 for src,suffix in [('job.json','job.json'),('exit.json','exit.json'),('output.log','output.log')]: (p/'results'/f'{name}_{suffix}').write_bytes((d/src).read_bytes())
 allrows.append(row)
for v in ['V0','V6']:
 allrows.append({'experiment':v,'host':platform.node(),'result_directory':str(R/v),'execution':'bounded synchronous exec; V6 download and extraction sessions polled to exit 0','dedicated_session':'none created','auxiliary_resources':'none created; PDFs and logs retained'})
(R/'RECLAMATION.json').write_text(json.dumps({'time':time.time(),'jobs':allrows,'notes':'No shared jobs stopped. No monitor/tunnel/service created. All six dedicated gtask sessions and workload PIDs absent. Local tmux socket/state are retained in run.'},indent=2))
for v in [f'V{i}' for i in range(7)]:
 rr=[x for x in allrows if x['experiment']==v]
 text='# 回收记录\n\n'
 for x in rr:
  if 'task' in x:text+=f"- 主机 {x['host']}；任务 {x['task']}；结果 {x['result_directory']}；exit=0；专属会话已结束、PID {x['runtime']['pid']} 已不存在、无直接子进程。\n"
  else:text+='- 短执行工具任务已退出；未建专属会话、监控器、隧道或服务。失败尝试、日志与下载材料均保留。\n'
 text+='\n细节及原始命令见run根的RECLAMATION.json；没有删除其他任务或共享资源。\n';(R/v/'RECLAMATION.md').write_text(text)
# Final report and source hash verification, including V0's successful freeze.
for v in [f'V{i}' for i in range(7)]:
 assert (R/v/'SPEC.md').exists() and (R/v/'src').is_dir() and (R/v/'results').is_dir()
 m=R/v/'freeze_manifest.json';f=json.loads(m.read_text());hashes=f.get('hashes',f);base=R/v if v in ['V0','V6'] else R
 for p,h in hashes.items():assert hashlib.sha256((base/p).read_bytes()).hexdigest()==h,(v,p)
before=json.loads((R/'input_hashes_before.json').read_text());now={str(p.relative_to(R.parents[1])):hashlib.sha256(p.read_bytes()).hexdigest() for p in (R.parents[1]/'input').rglob('*') if p.is_file()};assert before==now
(R/'FINAL_CHECKS.json').write_text(json.dumps({'input_files_unchanged':len(now),'all_experiment_directories':True,'all_primary_freezes_unchanged':True,'all_gtask_exits_zero':True,'all_sessions_and_pids_reclaimed':True,'checked_at':time.time()},indent=2))
print(json.dumps({'jobs_verified':len(jobs),'input_files_unchanged':len(now),'all_checks':'PASS'}))
