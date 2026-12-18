from timing import O,P,read,q,ThreadPoolExecutor,np,csv,zipfile,rows
ctrl=read(O/'c04_mech_skill/id300/controls.json')
kernel=read(O/'c04_selective/live/config.json')['kernel']
methods=['U','PG1','COARSE30_MPC','STRESS_TRAJ_B025']
def get(k):
 a=[]
 for m in methods:
  r=ctrl[m][k]
  p=O/'c04_stage2_history/english_v1/evaluation/paths'/kernel/k/r['field']/'result.json'
  if not p.exists():p=O/'c04_selective/live/paths'/k/r['field']/'result.json'
  v=read(p)
  assert all(v[key]==r[key] for key in r)
  a.append([v['stop_step'],int(v['status']=='converged'),v['seconds'],v['curve']+[v['Ccap']]*(500-v['stop_step']),str(p.relative_to(O))])
 return a
with ThreadPoolExecutor(12) as pool:res=list(pool.map(get,q['names']))
d={}
with (P/'physical_times.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['method','case','step','converged','seconds','source'])
 for j,m in enumerate(methods):
  t,z,s,c,p=map(np.array,zip(*(r[j] for r in res)))
  for k,a,b,x,y in zip(q['names'],t,z,s,p):w.writerow([m,k,a,b,x,y])
  print(m,t.mean(),z.sum(),s[z>0].mean(),np.max(abs(c/q['C'][:,int(j==2)]-1)),set(y.split('/')[0] for y in p))
  d[m]=c;d[m+'_t']=t;d[m+'_z']=z
np.savez_compressed(P/'physical.npz',**d)
