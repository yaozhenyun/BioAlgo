"""Dedicated relay SSH session guard; no credentials or API requests."""
from pathlib import Path
import argparse,json,os,pwd,signal,time,urllib.request
def read_proc(pid):
 p=Path('/proc')/str(pid)
 raw=(p/'stat').read_text();tail=raw[raw.rfind(')')+2:].split()
 return {'pid':pid,'uid':p.stat().st_uid,'ppid':int(tail[1]),'start':tail[19],
         'command':(p/'cmdline').read_bytes().replace(b'\0',b' ').strip().decode()}
def bind_session(reader=read_proc,start_pid=None,uid=None,user=None):
 uid=os.getuid() if uid is None else uid
 user=pwd.getpwuid(uid).pw_name if user is None else user
 current=os.getpid() if start_pid is None else start_pid
 for _ in range(12):
  r=reader(current)
  if r['uid']!=uid:raise RuntimeError('Refuse unrelated ancestor')
  if r['command']==f'sshd: {user}@notty':return r
  if r['command'].startswith('sshd:'):raise RuntimeError('Refuse non-dedicated SSH ancestor')
  current=r['ppid']
  if current<=1:break
 raise RuntimeError('Dedicated SSH session ancestor missing')
def terminate_own_session(bound,reader=read_proc,killer=os.kill):
 r=reader(bound['pid'])
 if any(r[k]!=bound[k] for k in ['pid','uid','start','command']):raise RuntimeError('SSH session identity changed')
 if r['uid']!=os.getuid():raise RuntimeError('SSH session owner changed')
 killer(bound['pid'],signal.SIGTERM)
def healthy(port,timeout):
 try:
  opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
  with opener.open(f'http://127.0.0.1:{port}/health',timeout=timeout) as r:
   return r.status==200 and json.loads(r.read(1024)).get('service')=='openai-local-relay'
 except Exception:return False
def main():
 a=argparse.ArgumentParser();a.add_argument('--port',type=int,default=18765);a.add_argument('--interval',type=float,default=10);a.add_argument('--timeout',type=float,default=5);a.add_argument('--failures',type=int,default=3);args=a.parse_args()
 if not (1024<=args.port<=65535 and 1<=args.interval<=60 and 1<=args.timeout<=10 and 2<=args.failures<=6):raise ValueError('Invalid guard limits')
 bound=bind_session();print(json.dumps({'event':'relay_guard_started','ssh_pid':bound['pid'],'port':args.port}),flush=True)
 misses=0
 while True:
  if healthy(args.port,args.timeout):misses=0
  else:
   misses+=1;print(json.dumps({'event':'relay_health_failure','consecutive':misses}),flush=True)
   if misses>=args.failures:
    print(json.dumps({'event':'ending_own_unhealthy_ssh_session','ssh_pid':bound['pid']}),flush=True)
    terminate_own_session(bound);return
  time.sleep(args.interval)
if __name__=='__main__':main()
