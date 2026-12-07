from pathlib import Path
import sys,os,tempfile,json,hashlib,subprocess
ROOT=Path('/opt/bioalgo')
RELEASE=Path('/opt/bioalgo/runtime/releases/cna-wgd-measured-source-20261206-r1')
PROJECT=ROOT/'cna_wgd_agent'
EVIDENCE=Path('/opt/bioalgo/runtime/releases/cna-wgd-admission-feedback-v112/evidence')
run=EVIDENCE/(sys.argv[1] if len(sys.argv)>1 else 'full-regression')
run.mkdir(exist_ok=False)
(run/'tmp').mkdir();tempfile.tempdir=str(run/'tmp')
os.environ['TMPDIR']=str(run/'tmp');os.environ['LLM_API_KEY']='offline-test-key';os.environ['LLM_BASE_URL']='http://127.0.0.1:1/v1'
for name in list(os.environ):
 if name!='LLM_API_KEY' and any(k in name.upper() for k in ('API_KEY','TOKEN','SECRET','PASSWORD')):os.environ.pop(name,None)
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.path.insert(0,str(PROJECT/'src'));os.chdir(PROJECT)
import runpy
paths=json.loads((EVIDENCE.parent/'studio/runtime-paths.json').read_text())
override=runpy.run_path(str(RELEASE/'studio/transport_bootstrap.py'))['install'](PROJECT,paths['transport_overrides'])
workflow=runpy.run_path(str(RELEASE/'studio/workflow_bootstrap.py'))['install'](PROJECT,paths['workflow_sources'])
from bioalgo.supplemental_copykat_compat import capture_source_attestation
from bioalgo import provider,role_budget
attestation=capture_source_attestation(PROJECT,run/'source-attestation.json')
protected=(ROOT/'cna_wgd_agent',ROOT/'runtime/studio',ROOT/'external_runs')

import threading
_open_context=threading.local()
_real_open=os.open
def resolved_write(value,dir_fd=None):
 if isinstance(value,int):
  target=os.readlink('/proc/self/fd/'+str(value))
  # Pipes/sockets are not relative filesystem paths beneath the working directory.
  return Path(target).resolve() if target.startswith('/') else None
 if not isinstance(value,(str,bytes,os.PathLike)):return None
 path=Path(os.fsdecode(value))
 if not path.is_absolute() and dir_fd is not None and dir_fd!=-1:
  path=Path(os.readlink('/proc/self/fd/'+str(dir_fd)))/path
 return path.resolve()
def check_write(value,dir_fd=None):
 path=resolved_write(value,dir_fd)
 if path is not None and any(path==base or path.is_relative_to(base) for base in protected):
  raise PermissionError('Regression fixture attempted a protected production write: '+str(path))
def guarded_open(path,flags,mode=0o777,*,dir_fd=None):
 # CPython open audit omits dir_fd. Carry the actual path in thread-local
 # context while preserving the original syscall and its dir_fd semantics.
 stack=getattr(_open_context,'stack',None)
 if stack is None:stack=[];_open_context.stack=stack
 stack.append((path,resolved_write(path,dir_fd)))
 try:return _real_open(path,flags,mode,dir_fd=dir_fd)
 finally:stack.pop()
os.open=guarded_open
def audit(event,args):
 if event=='socket.connect':
  address=args[1]
  if not isinstance(address,tuple) or len(address)<2 or address[0] not in ('127.0.0.1','::1') or address[1] in (18765,8765):raise PermissionError('No external model/network connection in regression')
 if event=='open':
  path,mode,flags=args
  if (isinstance(mode,str) and any(x in mode for x in ('w','a','x','+'))) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):
   stack=getattr(_open_context,'stack',[])
   check_write(stack[-1][1] if stack and stack[-1][0]==path else path)
 if event in ('os.remove','os.rmdir'):check_write(args[0],args[1])
 if event in ('os.mkdir','os.chmod'):check_write(args[0],args[2])
 if event in ('os.rename','os.link'):
  check_write(args[0],args[2]);check_write(args[1],args[3])
 if event=='os.symlink':check_write(args[1],args[2])
 if event=='subprocess.Popen':
  argv=args[1]
  if isinstance(argv,(list,tuple)) and argv and Path(str(argv[0])).name in ('docker','podman','ssh','curl','wget'):raise PermissionError('No external workload launch in regression')
sys.addaudithook(audit)
sys.path.insert(0,str(PROJECT/'tests'))
import pytest
code=pytest.main(['-q','-p','no:cacheprovider',*(sys.argv[2:] or ['tests']),'--junitxml='+str(run/'results.xml'),'--basetemp='+str(run/'pytest-tmp')])
receipt={'exit_code':code,'source_attestation':attestation,'module_files':{'provider':provider.__file__,'role_budget':role_budget.__file__},'module_sha256':{m.__name__:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (provider,role_budget)},'workflow_sources':workflow,'transport_sources':override,'fixture_scope':'Engineering regressions only; parent-process audit denies production writes, external sockets and external workload launches. Subprocess fixtures do not inherit audit hooks.'}
(run/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
raise SystemExit(code)
