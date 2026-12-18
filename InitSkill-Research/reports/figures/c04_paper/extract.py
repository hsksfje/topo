"""Rebuild analysis arrays from archived ID300 trajectories, without model calls."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,json,numpy as np
P=Path(__file__).resolve().parent
O=P.parents[2]/'output'
R=O/'c04_free_v2_id300'
S=O/'c04_selective/live'
C=O.parent/'standalone/InitSkill-TrajectorySkill/runs/c18_id300_resume_20261210/test_id300/cases'
U=O/'fixed20_selector_evolution_v2/paths/id/test_id'
def read(p):return json.loads(p.read_bytes())
rows=list(csv.DictReader((R/'cases.csv').open(encoding='utf-8-sig')))
def folder(k,h):
    for path in [R/'paths', S/'paths', O/'c04_free_v1/paths']:
        v=path/k/h
        if (v/'history.json').exists():return v
    for a in ['A1','A2']:
        v=O/'c04_v1_full/paths'/k/a
        if read(v/'result.json')['field']==h and (v/'history.json').exists():return v
    raise ValueError((k,h))
methods=['U','COARSE30_MPC','F','V2']
def get(row):
    k=row['case'];i=k.split('/')[1]
    prior=read(S/'ID300/B2'/k/'result.json')
    vr=read(R/k/'result.json')
    u=read(U/i/'U/history.json')
    cs=C/i
    d=read(cs/'coarse30/result.json')['candidates'][0]['design']
    c=read(cs/'paths'/d/'final_500.json')['history']
    arr=[u,c];paths=[]
    for v in (prior['F'],vr):
        f=folder(k,v['field']);paths.append(str(f.relative_to(O)))
        arr.append(read(f/'history.json'))
    data=[]
    for name,seq in zip(methods,arr):
        values=np.array([q['compliance'] for q in seq])
        assert list(range(len(seq)))==[q['step'] for q in seq]
        assert len(seq)==1+int(row[name+'_steps']) and np.isfinite(values).all() and min(values)>0
        assert abs(float(row[name+'_gain'])-100*(1-values[-1]/u[-1]['compliance']))<1e-8,(k,name)
        assert np.isclose(values[-1],(vr if name=='V2' else prior[name])['Ccap'],rtol=1e-10,atol=0)
        data.append(np.pad(values,(0,501-len(seq)),mode='edge'))
    return data,paths
if __name__=='__main__':
    assert len(rows)==len({r['case'] for r in rows})==300
    with ThreadPoolExecutor(6) as pool:
        out=list(pool.map(get,rows))
    c=np.array([q[0] for q in out]);t=np.array([[int(r[a+'_steps']) for a in methods] for r in rows])
    z=np.array([[int(r[a+'_conv']) for a in methods] for r in rows])
    np.savez_compressed(P/'data.npz',C=c,t=t,z=z,paths=np.array([q[1] for q in out]),names=[r['case'] for r in rows])
    print(t.mean(0),z.sum(0),100*(1-c[:,:,-1]/c[:,0:1,-1]).mean(0))
