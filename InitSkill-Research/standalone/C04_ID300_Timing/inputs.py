from pathlib import Path
import hashlib, json, csv
import numpy as np
from solver import SIMP, measure

ROOT = Path(__file__).resolve().parent
METHODS = ('F', 'F + skill')

def sha(file):
    return hashlib.sha256((ROOT/file).read_bytes()).hexdigest()

def load():
    with np.load(ROOT/'inputs.npz', allow_pickle=False) as raw:
        d = dict(raw)
    with (ROOT/'manifest.csv').open(newline='', encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    if len(rows)!=600 or len(set(d['names']))!=300 or d['x0'].shape!=(300,2,4096):
        raise ValueError('Incomplete input bundle')
    for n,r in enumerate(rows):
        i,j = divmod(n,2)
        if (r['case'],int(r['index']),r['method'],float(r['volume'])) != (d['names'][i],i,METHODS[j],d['volume'][i]):
            raise ValueError('Case mismatch')
    return d,rows

def validate(d, rows, i, j):
    x = d['x0'][i,j].copy()
    key = hashlib.sha256(json.dumps(x.tolist(), allow_nan=False).encode()).hexdigest()
    if key != rows[2*i+j]['field_sha256']:
        raise ValueError('Field hash mismatch')
    model = SIMP(d['force'][i],d['fixed'][i],d['volume'][i])
    if abs(model.physical(x).mean()-model.target)>1e-8:
        raise ValueError('Volume mismatch')
    return model,x

def check_initial(i,j,c0,rows):
    expected = float(rows[2*i+j]['C0'])
    if not np.isclose(c0,expected,rtol=1e-6,atol=1e-9):
        raise ValueError(f'Initial compliance mismatch {i}/{j}: {c0} vs {expected}')
    return abs(c0/expected-1)
