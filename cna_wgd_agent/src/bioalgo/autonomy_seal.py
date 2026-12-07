"""Prelaunch bindings and a hash-linked operator-independent event record.

Not a claim of tamper-proofness against the machine owner. It makes ordinary
configuration/source changes fail closed and preserves explicit launch evidence.
"""
from pathlib import Path
import json
import time
from .util import sha256, stable_hash, write_json


class CampaignSeal:
    def __init__(self,folder):
        self.folder=Path(folder).resolve()
        self.manifest=self.folder/'campaign-seal.json'
        self.events=self.folder/'campaign-events.jsonl'

    def create(self,config,files):
        if self.manifest.exists() or self.events.exists(): raise FileExistsError('Campaign already sealed')
        self.folder.mkdir(parents=True,exist_ok=True)
        bound={str(Path(p).resolve()):sha256(p) for p in files}
        value={'version':1,'configuration':config,'files':bound,
               'independence':'After launch: no operator candidate edits, instructions, policy changes or parent selections',
               'created_unix':time.time()}
        write_json(self.manifest,value)
        self.digest=sha256(self.manifest)
        self.previous='0'*64
        self.append('launch',{'seal_sha256':self.digest})
        return value

    def verify(self):
        if sha256(self.manifest)!=self.digest: raise ValueError('Campaign seal changed after launch')
        meta=json.loads(self.manifest.read_text())
        for path,digest in meta['files'].items():
            if not Path(path).is_file() or sha256(path)!=digest:
                raise ValueError('Campaign source/configuration changed after launch: '+path)
        return meta

    def append(self,event,payload):
        record={'sequence':getattr(self,'sequence',0),'previous_sha256':self.previous,
                'event':event,'payload':payload,'time_unix':time.time()}
        record['sha256']=stable_hash(record)
        with self.events.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
        self.previous=record['sha256']; self.sequence=record['sequence']+1
        return record


def verify_events(folder):
    folder=Path(folder)
    previous='0'*64; rows=[]
    for sequence,line in enumerate((folder/'campaign-events.jsonl').read_text().splitlines()):
        row=json.loads(line); digest=row.pop('sha256')
        if row['sequence']!=sequence or row['previous_sha256']!=previous or stable_hash(row)!=digest:
            raise ValueError('Campaign event chain changed')
        rows.append(row); previous=digest
    if not rows or rows[0]['event']!='launch' or rows[0]['payload']['seal_sha256']!=sha256(folder/'campaign-seal.json'):
        raise ValueError('Launch seal mismatch')
    return rows
