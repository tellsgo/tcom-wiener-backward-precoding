from pathlib import Path
import json,subprocess,shutil,os,datetime
R=Path(__file__).resolve().parent;tmux=shutil.which('tmux') or '/opt/homebrew/bin/tmux';out={}
for v in ['E4','E6','E5']:
 name=f'm3-{v}-073456';d=R/'infra/task_state'/name;end=json.loads((d/'exit.json').read_text());assert end['exit_code']==0
 for src,dst in [('exit.json','protected_exit.json'),('job.json','protected_job.json'),('output.log','protected_output.log')]:shutil.copy2(d/src,R/v/'results'/dst)
 live=subprocess.run([tmux,'-f','/dev/null','-S',str(R/'infra/tasks.sock'),'has-session','-t','='+name],capture_output=True,text=True)
 pid=json.loads((R/v/'results/runtime.json').read_text())['pid'];ps=subprocess.run(['/bin/ps','-p',str(pid),'-o','pid=,ppid=,command='],capture_output=True,text=True)
 assert live.returncode!=0 and ps.returncode!=0
 assert 'DONE '+v in (d/'output.log').read_text() and (R/v/'results/all_runs.json').exists()
 out[v]={'name':name,'exit_code':0,'session_ended':True,'workload_pid':pid,'workload_pid_absent':True,'session_check_returncode':live.returncode,'session_check_stderr':live.stderr.strip(),'log_verified':True,'source_task_state':str(d.relative_to(R)),'checked_at':datetime.datetime.now().astimezone().isoformat()}
 (R/v/'RECLAMATION.md').write_text(f'''# 托管与回收

- 任务：{name}；主机见 results/runtime.json。
- 退出码0；已回读完整日志并确认DONE，结果行数/统计/预算另经根目录INTEGRITY.json审计。
- 专属tmux会话已结束（has-session非零）；工作负载PID {pid} 已不存在。
- 未创建SSH隧道、服务、定时器或日志跟随器；无需停止共享进程。
- 保留 results/protected_{{job,exit}}.json、protected_output.log 与 infra/task_state/ 原始托管证据。未归档、未删失败或不利行。
''')
processes=subprocess.run(['/bin/ps','-axo','pid=,ppid=,command='],capture_output=True,text=True,check=True).stdout.splitlines()
owned=[x.strip() for x in processes if str(R) in x and ('_worker' in x or '/usr/bin/python3 -u E' in x or 'tmux' in x) and 'closeout.py' not in x and 'exec_command' not in x]
assert not owned,owned
out['task_owned_leftovers']=owned;out['resources_created']='three dedicated tmux jobs only; no tunnels/services/timers/followers';out['all_reclaimed']=True
(R/'RECLAMATION.json').write_text(json.dumps(out,indent=2,ensure_ascii=False));print('All three jobs exited 0; sessions and workload PIDs absent; no owned child jobs remain.')
