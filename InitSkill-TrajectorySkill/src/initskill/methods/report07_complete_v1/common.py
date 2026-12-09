"""Immutable identities, explicit resource accounting and dataset roles."""
from dataclasses import asdict,dataclass
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[4]
DATA=ROOT/'data/META64_stratified_3000_v1'
OUT=ROOT/'research_results/report07_complete_v1/run01'
MODEL='deepseek-v4-1-flash-261017'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def rows(p):return [json.loads(l) for l in Path(p).read_text(encoding='utf-8').splitlines() if l.strip()]
def json_value(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError('Not a JSON value: '+type(v).__name__)
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,allow_nan=False,default=json_value).encode()).hexdigest()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False,default=json_value)+'\n',encoding='utf-8');q.replace(p)
def append(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:f.write(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n')
def number(v,lo=-float('inf'),hi=float('inf')):
    if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('Invalid finite bounded number')
    return v
def keys(v,required,optional=()):
    if not isinstance(v,dict) or not set(required)<=set(v) or set(v)-set(required)-set(optional):raise ValueError('Unexpected/missing fields')


@dataclass(frozen=True)
class Protocol:
    information:str='P0'
    cap:int=500
    candidates:int=1
    trial_steps:int=0
    total_FE:int=2000
    max_logit_change:float=.2
    max_rules:int=5
    revisions:int=3
    min_common:int=30
    min_net_win:int=1
    api_calls:int=10000
    output_tokens:int=12000
    seed:int=20261126
    def __post_init__(self):
        if self.information not in ('P0','P1') or self.cap<60 or self.candidates not in (1,2,3) or self.trial_steps not in (0,5,10):raise ValueError('Invalid common protocol')
        if self.total_FE<1 or not 0<self.max_logit_change<=.2 or not 0<=self.revisions<=3 or not 1<=self.max_rules<=5:raise ValueError('Invalid bounds')
    def json(self):return asdict(self)


class Ledger:
    def __init__(self,path,limits=None):
        self.path=Path(path);self.events=rows(path) if self.path.exists() else [];self.limits=limits or {}
    def count(self,resource):return sum(e['amount'] for e in self.events if e['resource']==resource)
    def charge(self,resource,amount=1,**metadata):
        number(amount,0)
        if self.count(resource)+amount>self.limits.get(resource,float('inf')):raise RuntimeError('Resource budget exhausted: '+resource)
        event=dict(resource=resource,amount=amount,unix=time.time(),**metadata);append(self.path,event);self.events.append(event)
    def summary(self):return {k:self.count(k) for k in sorted({e['resource'] for e in self.events})}


def npz(p,**values):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.stem+'.tmp.npz')
    np.savez_compressed(q,**values);q.replace(p)


def provenance(code_root=None):
    directory=Path(code_root or Path(__file__).parent)
    paths=list(directory.glob('*.py'))
    paths+=[ROOT/'src/initskill/physics.py',ROOT/'src/initskill/initializers.py',ROOT/'src/initskill/io.py',ROOT/'src/initskill/llm.py',ROOT/'src/initskill/sensitivity_initializers.py',
            ROOT/'src/initskill/methods/trajectory_corpus50_v1/solver.py',
            ROOT/'src/initskill/methods/trajectory_skill50_v1/geometry.py',
            ROOT/'src/initskill/methods/evidence_skill_pilot_v1/core.py']
    paths.append(ROOT/'reports/cap500_analysis_20261126/retained23_definitions_sources.csv')
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def freeze_manifest(out,protocol,selection):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    value=dict(schema='report07-complete-v1',protocol=protocol.json(),selection=selection,model=MODEL,
               thinking='enabled',reasoning_effort='low',code_sha256=provenance(),
               train_manifest_sha256=sha(DATA/'manifests/train1000.jsonl'),
               split_sha256={name:sha(DATA/'manifests'/name) for name in ('train1000.jsonl','valid100.jsonl','test_id300.jsonl','test_ood300.jsonl','test_cr300.jsonl')})
    if (out/'manifest.json').exists():
        if read(out/'manifest.json')!=value:raise ValueError('Run identity changed; use a new output')
    else:
        dump(out/'manifest.json',value)
        for p in value['code_sha256']:
            dest=out/'source_snapshot'/p;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/p).read_bytes())
    return value


def verify_manifest(out):
    value=read(Path(out)/'manifest.json')
    for p,h in value['code_sha256'].items():
        if sha(ROOT/p)!=h:raise ValueError('Frozen source changed: '+p)
    if sha(DATA/'manifests/train1000.jsonl')!=value['train_manifest_sha256']:raise ValueError('Training identities changed')
    for name,h in value['split_sha256'].items():
        if sha(DATA/'manifests'/name)!=h:raise ValueError('Data split changed: '+name)
    return value
