"""Load precisely bound transport modules before importing any model consumer.

Scientific modules, assets and frozen upstream keep their canonical identities.
No module in an already-running legacy invocation is changed by this adapter.
"""
from pathlib import Path
import hashlib,importlib,importlib.util,json,os,stat,sys,tempfile

NAMES=('bioalgo.role_budget', 'bioalgo.response_stream', 'bioalgo.provider')

def _bytes(path):
    path=Path(path)
    if not path.is_absolute():raise ValueError('Override source must be absolute')
    at=Path(path.anchor)
    for part in path.parts[1:]:
        at/=part
        if at.is_symlink():raise ValueError('Indirect override source')
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd,'rb') as f:
        info=os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid() or info.st_size>2*1024*1024:raise ValueError('Invalid override source')
        raw=f.read(2*1024*1024+1);after=os.fstat(f.fileno())
    if (info.st_ino,info.st_size,info.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):raise ValueError('Override changed during verification')
    return path,raw

def install(project,bindings):
    project=Path(project).resolve();source=project/'src/bioalgo'
    if not isinstance(bindings,dict) or set(bindings)!=set(NAMES):raise ValueError('Exactly the bound transport inventory is required')
    prepared={}
    for name in NAMES:
        binding=bindings[name]
        if not isinstance(binding,dict) or set(binding)!={'path','sha256'}:raise ValueError('Invalid transport binding')
        path,raw=_bytes(binding['path'])
        if hashlib.sha256(raw).hexdigest()!=binding['sha256']:raise ValueError('Transport source binding differs')
        prepared[name]=(path,raw,dict(binding))
    package=importlib.import_module('bioalgo')
    if Path(package.__file__).resolve()!=source/'__init__.py' or [Path(p).resolve() for p in package.__path__]!=[source]:
        raise ValueError('Scientific package is not the canonical project')
    prior_modules={name:sys.modules.get(name) for name in NAMES}
    absent=object();prior_attrs={name:getattr(package,name.rsplit('.',1)[1],absent) for name in NAMES}
    # Validate every existing object before changing either module.
    for name,existing in prior_modules.items():
        if existing is not None:
            if (getattr(existing,'__bioalgo_transport_binding__',None)!=prepared[name][2] or
                    Path(existing.__file__).resolve()!=prepared[name][0] or
                    prior_attrs[name] is not existing):
                raise ValueError('Transport was imported before its versioned bootstrap')
    try:
        for name in NAMES:
            if prior_modules[name] is not None:continue
            path,raw,binding=prepared[name]
            spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
            sys.modules[name]=module
            # Execute the exact verified bytes; do not read stale bytecode or
            # reread a mutable source through the import loader.
            exec(compile(raw,str(path),'exec'),module.__dict__)
            module.__bioalgo_transport_binding__=binding
            setattr(package,name.rsplit('.',1)[1],module)
    except BaseException:
        for name,previous in prior_modules.items():
            if previous is None:sys.modules.pop(name,None)
            else:sys.modules[name]=previous
            attribute=name.rsplit('.',1)[1]
            if prior_attrs[name] is absent:
                if hasattr(package,attribute):delattr(package,attribute)
            else:setattr(package,attribute,prior_attrs[name])
        raise
    return {'kind':'versioned_transport_overrides_v1','scientific_project':str(project),
            'modules':{name:prepared[name][2] for name in NAMES},
            'scope':'Provider, role budget and stream framing use versioned engineering sources; scientific modules and assets retain canonical paths.'}

def archive(folder,record):
    target=Path(folder)/'runtime_overrides';target.mkdir(exist_ok=False)
    artifacts=[];rows={}
    for name in NAMES:
        binding=record['modules'][name];path,raw=_bytes(binding['path'])
        if hashlib.sha256(raw).hexdigest()!=binding['sha256']:raise ValueError('Transport changed before archive')
        output=target/(name.rsplit('.',1)[1]+'.py');output.write_bytes(raw);artifacts.append(output)
        rows[name]={**binding,'archived_path':str(output),'archived_sha256':binding['sha256']}
    output=target/'effective-source-map.json'
    output.write_text(json.dumps({**record,'modules':rows,'canonical_snapshot_scope':'code_snapshot/bioalgo retains the unchanged canonical package; these named modules execute the archived override sources.'},sort_keys=True,indent=2)+'\n')
    artifacts.append(output)
    for p in artifacts:
        with p.open('rb') as f:os.fsync(f.fileno())
    fd=os.open(target,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return artifacts
