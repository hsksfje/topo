from pathlib import Path
import numpy as np
import policy as pol
from common import read,digest
from solver import SIMP,measure,converged,_record
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
F=read(ROOT/'formula.json')
def load():
    global A
    with np.load(DATA/'archive.npz',allow_pickle=False) as raw:A=dict(raw)
    if (A['X'].shape!=(500,3,4096) or len(set(A['groups']))!=500 or
        len(set(A['names']))!=500 or A['F'].shape!=(300,4096)):
        raise ValueError('Incomplete input')
    return A

def prepare(i):
    k=str(A['names'][i])
    if not k.startswith('train/' if i<200 else 'test_id/'):raise ValueError('Wrong split')
    m=SIMP(A['force'][i],A['fixed'][i],A['volume'][i])
    p=dict(volume_fraction=m.target)
    for a,xy,v in [('force','load_xy','forces'),('fixed','support_xy','support_axes')]:
        arr=A[a][i].reshape(65,65,2)[:,::-1]
        pos=np.argwhere(arr.any(axis=2))
        p[xy]=(pos/64).tolist()
        p[v]=arr[tuple(pos.T)].astype(int if a=='fixed' else float).tolist()
    X=A['X'][i]
    refs=np.stack([m.physical(x) for x in X])
    if not np.isfinite(refs).all() or np.max(abs(refs.mean(1)-m.target))>1e-8:
        raise ValueError('Reference volume mismatch '+k)
    shape=pol.shape_fields(p,refs)
    def make(config):
        return pol.design(m,X,refs,shape,config['table'],config['formula'])
    if i>=200:
        gap=np.max(abs(make(F)-A['F'][i-200]))
        if not gap<1e-7:raise ValueError(f'Frozen F mismatch {k}: {gap}')
    return k,m,p,refs,make

def check(i):
    k,m,p,refs,make=prepare(i)
    x=make(F)
    d,_=pol.describe(m,p,x,refs,F['formula'],None)
    return k,digest(x.tolist()),digest(d)

def solve(m,x,limit):
    h=[]
    for t in range(limit+1):
        if t:
            prev,old=x,ev['compliance']
            x=m.update(x,ev)
        ev=measure(m,x)
        h.append(_record(t,ev,x,prev,old) if t else _record(t,ev))
        ok=converged(h,m.target)
        if ok:break
    return dict(step=t,converged=ok,C0=h[0]['compliance'],Cend=h[-1]['compliance'])
