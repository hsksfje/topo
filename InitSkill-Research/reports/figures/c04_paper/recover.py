"""Recover comparison data from the archived benchmark. Run from the project."""
from pathlib import Path
import numpy as np,csv,json,zipfile
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parent
R=P.parents[2]
O=R/'output'
B=O/'topo_share/extracted/new_package/results_id_ood/full_evaluation'
M=R/'standalone/InitSkill-Multiref-ID300/data'
def read(p):return json.loads(p.read_bytes())
def stop(h,v):
 streak=0
 for i,r in enumerate(h[:501]):
  assert r['step']==i
  if i==0:continue
  prev=h[i-1]['compliance']
  ok=abs(r['compliance']-prev)<=1e-4*max(abs(prev),1e-30) and 0<=r['max_dx']<=.01 and abs(r['volume']-v)<=1e-8 and 0<=r['residual']<1e-6
  streak=streak+1 if ok else 0
  if i>=60 and streak>=10:
   cs=[x['compliance'] for x in h[i-10:i+1]]
   if max(cs)-min(cs)<=5e-4*max(abs(cs[-1]),1e-30):return i,True
 assert len(h)>=501
 return 500,False
def bench(row):
 p=B/split/method/row['source_task_id']/'result.json'
 r=read(p)
 assert r['identity']['task_key']==row['task_key'] and r['identity']['group_id']==row['group_id']
 h=r['history']
 if split=='test_id300':t,z=stop(h,row['volume_fraction'])
 else:
  d=ood[label][row['task_key']]
  t,z=d['stop_step'],d['status']=='converged'
  assert abs(h[t]['compliance']/d['C_cap']-1)<1e-9
 c=[x['compliance'] for x in h[:t+1]]
 return t,z,r['seconds'] if t==r['stop_step'] else np.nan,c+[c[-1]]*(500-t)
ood=read(M/'ood300/baselines.json')
q=np.load(P/'data.npz')
out=[]
arrays={}
with ThreadPoolExecutor(12) as pool:
 for split,src in [('test_id300',M/'test_id300.jsonl'),('test_ood300',M/'ood300/test_ood300.jsonl')]:
  rows={d['task_key']:d for d in map(json.loads,src.read_text().splitlines())}
  names=q['names'] if split=='test_id300' else list(rows)
  for method,label in zip(['uniform','ulu','wang','cnn','meta','early'],['Uniform','Ulu PCA＋NN','Wang PCA＋NN','Yu CNN','Meta-neural','Early Trajectories']):
   vals=list(pool.map(bench,[rows[n] for n in names]))
   t,z,s,c=map(np.array,zip(*vals))
   if method=='uniform':u=c
   print(split,method,label,t.mean(),z.sum(),100*(1-c[:,-1]/u[:,-1]).mean(),np.isfinite(s[z]).sum(),np.nanmean(s[z]),flush=True)
   if split=='test_id300':
    arrays[method]=c;arrays[method+'_t']=t;arrays[method+'_z']=z
   for n,a,b,x in zip(names,t,z,s):out.append([method,n,a,int(b),x])
np.savez_compressed(P/'learned.npz',**arrays,names=q['names'])
with (P/'benchmark_times.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['method','case','step','converged','seconds']);w.writerows(out)
imgs=[]
for i in [220,88,109,45]:
 name=q['names'][i].split('/')[-1]
 im=np.load(P/'examples'/(name+'.npz'))['fields']
 def density(m,step):
  with np.load(B/'test_id300'/m/name/f'state_{step}.npz') as f:return f['density'].reshape(64,64).T[::-1]
 assert abs(im[1]-density('uniform','final')).mean()<.003
 imgs.append([density(m,'0000') for m in ['ulu','wang','cnn','meta','early']]+[im[4],im[6]])
np.savez_compressed(P/'initials.npz',images=imgs)
