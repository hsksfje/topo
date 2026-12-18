"""Read the project archives to rebuild the dataset illustrations."""
from pathlib import Path
import os, csv, json, zipfile, hashlib, io
import numpy as np
from collections import Counter
P=Path(__file__).resolve().parent
R=P.parents[2]
D=R/'standalone'
M=D/'InitSkill-Multiref-ID300/data'
cr=Path(os.environ.get('C04_UNIFORM_CR',R/'output/c04_sample_uniform_cr'))
fixed=R/'output/fixed20_selector_evolution_v2/paths'
dev=set(json.loads((R/'output/c04_four_f_id300/split/panels.json').read_text())['dev200'])
spec=[('Train1000',D/'InitSkill-TrajectorySkill/data','manifests/train1000','physical'),
      ('ID300',M,'test_id300','physical'),('OOD300',M/'ood300','test_ood300','physical'),
      ('CR300',D/'InitSkill-C04-CR300/data','test_cr300','cr300')]
def run3(pts):
 s=set(map(tuple,pts))
 return any((x-a,y-b) in s and (x+a,y+b) in s for x,y in s for a,b in [(1,0),(0,1),(1,1),(1,-1)])
def extract():
 data=[]
 for tag,folder,manifest,archive in spec:
  with zipfile.ZipFile(folder/(archive+'.zip')) as z:
   for line in (folder/(manifest+'.jsonl')).read_text().splitlines():
    r=json.loads(line)
    def load(k):
     v=r['assets'][k];raw=z.read(v['path'])
     assert hashlib.sha256(raw).hexdigest()==v['sha256']
     return np.load(io.BytesIO(raw),allow_pickle=False)
    assert r['source_key']==r['task_key'] and r['nx']==r['ny']
    n=r['nx'];v=load('target_vf').item()
    d=dict(dataset=tag,case=r['task_key'],group=r['group_id'],n=n,v=v,dev=r['task_key'] in dev)
    assert v==r['volume_fraction']
    for key,field in [('load','forces'),('support','normals')]:
     a=load(field);xy=np.argwhere(np.any(a!=0,axis=2))
     assert a.shape==(n+1,n+1,2) and len(xy)==r[key+'_nodes']
     d[key]=np.column_stack([xy,a[tuple(xy.T)]]).tolist()
     d[key+'_run']=run3(xy)
    data.append(d)
 return data
if __name__=='__main__':
 data=extract()
 for tag,*_ in spec:
  g=[r for r in data if r['dataset']==tag]
  print(tag,len(g),len(set(r['group'] for r in g)),sum(r['dev'] for r in g),Counter((r['load_run'],r['support_run']) for r in g))
  for f in ['load','support','v']:
   x=np.array([len(r[f]) if f!='v' else r[f] for r in g])
   print(f,x.min(),np.median(x),x.max(),x.mean(),sum(x==1),sum(x==2))
def select(data):
 preferred={x['case'] for x in json.loads((P/'sample_cases.json').read_text())}
 fields={}
 selected=[]
 train={r['case']:r for r in csv.DictReader(next((R/'output').glob('C04_Train*/总索引*csv')).open(encoding='utf-8-sig')) if r['method']=='U'}
 def result(r):
  key=r['case'];split,name=key.split('/')
  if split=='train':
   rec=train[name]
   assert rec['group_id']==r['group']
   if rec['status']!='converged':return
   f=R/'output/c04_fskill/archive'/key/'U.npz'
   if not f.exists():return
   with np.load(f) as raw:
    np.testing.assert_allclose(raw['x0'],r['v'],rtol=0,atol=1e-12)
    np.testing.assert_allclose(raw['rho0'],r['v'],rtol=0,atol=1e-12)
    return raw['rho_stop'],int(rec['T500'])
  fine=split=='test_cr'
  base=cr/'cases'/name/'uniform' if fine else fixed/split[5:]/split/name/'U'
  if not (base/'result.json').is_file():return
  rec=json.loads((base/'result.json').read_text())
  if rec['status']!='converged':return
  step=rec['stop_step']
  if fine:
   assert rec['case']==key
   path=base.parent/'paths'/rec['selected_path']
   f=path/f'state_{step:04d}.npz'
   checkpoint=json.loads((path/'checkpoint.json').read_text())
   history=checkpoint['history']
   assert checkpoint['file']==f.name and hashlib.sha256(f.read_bytes()).hexdigest()==checkpoint['sha256']
  else:
   assert rec['action']['baseline']=='Uniform'
   path=base
   history=json.loads((path/'history.json').read_text())
   f=path/'state_final.npz'
  assert len(history)==step+1 and history[-1]['step']==step
  tail=history[-10:]
  c=np.array([q['compliance'] for q in history[-11:]])
  assert np.max(np.abs(np.diff(c)/c[:-1]))<=1e-4 and np.ptp(c)/c[-1]<=5e-4
  assert all(0<=q['max_design_change']<=.01 and abs(q['volume']-r['v'])<=1e-8
             and 0<=q['residual']<1e-6 for q in tail)
  with np.load(path/('design.npz' if fine else 'state_0000.npz')) as initial:
   for field in ['x','density']:
    np.testing.assert_allclose(initial[field],r['v'],rtol=0,atol=1e-12)
  with np.load(path/'boundary_conditions.npz') as bc:
   for kind in ['load','support']:
    a=np.zeros((r['n']+1,r['n']+1,2))
    for x,y,b,c in r[kind]:a[int(x),int(y)]=b,c
    a=a[:,::-1].ravel()
    if kind=='load':np.testing.assert_allclose(bc['force'],a)
    else:np.testing.assert_array_equal(bc['fixed_dofs'],np.flatnonzero(a))
  with np.load(f) as raw:
   if 'step' in raw:assert raw['step'].item()==step
   return raw['density'],step
 def accept(r,j):
  if r['dev']:return False
  if r['dataset']=='OOD300':
   return (r['load_run'],r['support_run'])==[(False,True),(True,False),(True,True)][j]
  return min(3,len(r['load']))==j+1
 def score(r,j):
  if r['case'] in preferred:return -1

  a=np.array(r['load']+r['support'])[:,:2]/r['n']
  dist=np.linalg.norm(a[None]-a[:,None],axis=2)+np.eye(len(a))
  dense=r['dataset']=='OOD300'
  return abs(r['v']-[.19,.30,.41][j])+(.001*(abs(len(r['load'])-[1,24,24][j])+abs(len(r['support'])-[32,3,32][j])) if dense else .04*(abs(len(r['support'])-[2,3,4][j])+abs(len(r['load'])-j-1))+max(.18-dist.min(),0))
 for tag,*_ in spec:
  for j in range(3):
   for r in sorted([x for x in data if x['dataset']==tag and accept(x,j)],key=lambda x:score(x,j)):
    ret=result(r)
    if ret is None:continue
    rho,step=ret
    assert abs(rho.mean()-r['v'])<1e-8
    k=tag+'_'+str(j)
    fields[k]=rho.reshape(r['n'],r['n'],order='F')[::-1]
    original=dict(source_key=r['case'],nx=r['n'],ny=r['n'],load_nodes=len(r['load']),support_nodes=len(r['support']),volume_fraction=r['v'])
    assert 60<=step<=500 and np.isfinite(rho).all() and rho.min()>=0 and rho.max()<=1.0000001
    selected.append(dict(r,key=k,step=step,original=original,method='Uniform',status='converged'))
    print(k,r['case'],step,round(r['v'],4),len(r['load']),len(r['support']))
    break
 assert len(fields)==12
 np.savez_compressed(P/'sample_density.npz',**fields)
 (P/'sample_cases.json').write_text(json.dumps(selected,indent=1))
 with (P/'dataset_counts.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['dataset','case','group','grid','volume','validation','loads','supports','load_run','support_run'])
  for r in data:w.writerow([r[a] for a in ['dataset','case','group','n','v','dev']]+[len(r['load']),len(r['support']),int(r['load_run']),int(r['support_run'])])
if __name__=='__main__':select(data)
