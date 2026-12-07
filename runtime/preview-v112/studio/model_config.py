"""Server-owned API profiles; public catalog never contains credentials."""
from pathlib import Path
import json, os, re, stat, urllib.request, concurrent.futures
STATE=Path('/opt/bioalgo/runtime/studio')
PROFILES={'openai-relay':('OpenAI · 本地中转','http://127.0.0.1:18765/v1'),
          'openai':('OpenAI · 直连','https://api.openai.com/v1'),
          'tsinghua':('清华中转','https://lab.cs.tsinghua.edu.cn/ai-platform/sub2api/v1')}
MODEL=re.compile(r'^[A-Za-z0-9][A-Za-z0-9_./:+-]{0,199}$')
def private(path):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd) as f:
        st=os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid() or st.st_mode&0o077 or st.st_size>65536:
            raise ValueError('Invalid credential file')
        value=json.load(f)
    if not isinstance(value,dict) or not isinstance(value.get('api_key'),str) or not value['api_key'].strip():
        raise ValueError('Credential not configured')
    return value
def credentials(options=None):
    options=options or {}
    profile=options.get('api_profile')
    if profile is None:
        current=private(STATE/'credentials.json')
        profile=next((k for k,(_,url) in PROFILES.items() if url==current.get('base_url')),None)
    if profile not in PROFILES:raise ValueError('Unknown API profile')
    value=private(STATE/'credential-profiles'/(profile+'.json'))
    if value.get('base_url')!=PROFILES[profile][1]:raise ValueError('Unexpected API destination')
    model=options.get('model','gpt-6.2-sol')
    secondary=options.get('secondary_model', 'gpt-6.2-sol' if 'model' not in options else None)
    if secondary is not None:
        if not isinstance(secondary,str) or not MODEL.fullmatch(secondary):raise ValueError('Invalid secondary model ID')
        value={**value,'secondary_model':secondary}
    if not isinstance(model,str) or not MODEL.fullmatch(model):raise ValueError('Invalid model ID')
    if options.get('base_url',value['base_url'])!=value['base_url']:raise ValueError('Pinned API destination changed')
    return {**value,'api_profile':profile,'model':model}
def public(value):
    return {k:value[k] for k in ('api_profile','model','base_url','secondary_model') if k in value}
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None
def catalog(profile=None):
    default=public(credentials())
    rows=[]
    for key,(label,url) in PROFILES.items():
        try:
            auth=credentials({'api_profile':key})
            row={'id':key,'label':label,'base_url':url,'default_model':auth['model'],'models':list(dict.fromkeys((auth['model'],auth['secondary_model']))),
                 'discovery':'not_requested','message':'可读取接口模型列表，或手动输入模型 ID。'}
            if profile==key:
                try:
                    req=urllib.request.Request(url+'/models',headers={'Authorization':'Bearer '+auth['api_key']})
                    with urllib.request.build_opener(NoRedirect).open(req,timeout=8) as response:
                        raw=response.read(2*1024*1024+1)
                    if len(raw)>2*1024*1024:raise ValueError('Catalog too large')
                    data=json.loads(raw)['data']
                    models=sorted({v['id'] for v in data if isinstance(v,dict) and isinstance(v.get('id'),str) and MODEL.fullmatch(v['id'])})
                    row.update(models=sorted(set(models+row['models'])),discovery='ok',message='接口返回的模型列表；具体调用权限以接口响应为准。')
                except Exception:
                    row.update(discovery='unavailable',message='模型列表读取失败，保留配置模型；可手动填写该接口支持的模型 ID。')
            rows.append(row)
        except (OSError,ValueError):
            continue
    return {'schema_version':1,'profiles':rows,'default':default}
