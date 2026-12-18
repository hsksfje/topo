"""Trace archived wall times from the project. Run inside the original repository."""
import numpy as np, csv, json, zipfile
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parent
R=P.parents[2]
O=R/'output'
T=R/'standalone/InitSkill-TrajectorySkill/runs/c18_id300_resume_20261210/test_id300/cases'
q=np.load(P/'data.npz')
paths=q['paths']
def read(p):return json.loads(p.read_bytes())
def rows(n):return list(csv.DictReader((P/n).open(encoding='utf-8-sig')))
eq={r['case']:r for r in rows('id300_terminal_metrics.csv') if r['method']=='equal_mean'}
def timing(name,case,p,t,c):
 d=read(p)
 assert d['stop_step']==int(t) and abs(float(c)-d.get('Ccap',d.get('C500')))<1e-6,(p,t,c)
 return name,case,d.get('seconds',float('nan')),str(p.relative_to(R)),d['status'],t
def collect(i):
 r=cases[i];k=r['case'];m=k.split('/')[1];u=O/'fixed20_selector_evolution_v2/paths/id'/k/'U/result.json'
 out=[]
 for j,(name,path) in enumerate(zip(['uniform','coarse','fixed','full'],[u,None,*[O/f/'result.json' for f in paths[i]]])):
  if path is None:
   h=read(T/m/'coarse30/result.json')['candidates'][0]['design']
   path=T/m/'paths'/h/'final_500.json'
  out.append(timing(name,k,path,q['t'][i,j],q['C'][i,j,-1]))
 h=read(T/m/'equal_mean/result.json')['candidates'][0]['design']
 out.append(timing('equal',k,T/m/'paths'/h/'final_500.json',eq[m]['T500'],eq[m]['C_final']))
 return out
def dev(r):
 for root in ['c04_selective/live','c04_single_round','c04_fixed_reselect','c04_joint/live']:
  p=O/root/'paths'/r['case']/r['field']/'result.json'
  if p.exists():return timing(r['name'],r['case'],p,r['stop_step'],r['Ccap'])
 raise ValueError(r)
cases=rows('paired.csv')
with ThreadPoolExecutor(12) as pool:
 data=sum(pool.map(collect,range(300)),[])
 data+=list(pool.map(dev,rows('Dev200_cases.csv')))
with (P/'times.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['method','case','seconds','source','status','stop_step']);w.writerows(data)
for name in dict.fromkeys(x[0] for x in data):
 a=[x for x in data if x[0]==name];print(name,len(a),sum(np.isnan(x[2]) for x in a),np.mean([x[2] for x in a]),Counter(x[3].split('/')[1] for x in a))
