import json,hashlib,math
from pathlib import Path
import numpy as np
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


