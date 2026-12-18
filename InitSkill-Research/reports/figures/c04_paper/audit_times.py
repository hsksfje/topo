"""Produce the time coverage and rerun list from the packaged CSV files."""
from summarize import data,P
import csv,math,statistics
from collections import defaultdict
records={}
def put(split,m,k,z,s,group):
 key=split,m,k
 assert key not in records
 t=float(s)
 if not z:state='not_converged'
 elif not math.isfinite(t):state='missing_elapsed' if m=='F + skill' else 'stop_mismatch'
 else:
  assert t>0
  state='timed'
 records[key]=[group,int(z),round(t,8) if state=='timed' else '',state,'unverified']
for r in data('benchmark_times.csv'):
 split=r['case'].split('/')[0]
 if split=='test_id' and r['method']=='uniform':continue
 put(split,r['method'],r['case'],int(r['converged']),r['seconds'],'benchmark')
for r in data('physical_times.csv'):
 put('test_id',{'U':'uniform','COARSE30_MPC':'coarse','PG1':'geometry','STRESS_TRAJ_B025':'stress'}[r['method']],r['case'],int(r['converged']),r['seconds'],'physical')
for r in data('times.csv'):
 m=r['method']
 if m in ['coarse','uniform']:continue
 put('validation' if m.startswith('A') else 'test_id',{'full':'F + skill'}.get(m,m),r['case'],r['status']=='converged',r['seconds'],r['source'].split('/')[1])
ood={r['case']:r['seconds'] for r in data('ood_coarse_times.csv')}
for k in sorted(set(k for s,m,k in records if s=='test_ood')):
 put('test_ood','coarse',k,k in ood,ood.get(k,'nan'),'ood_archive')
assert len(records)==6300
with (P/'rerun.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['split','method','case','archive','converged','eligible_seconds','timing_status','same_machine'])
 for k,v in sorted(records.items()):w.writerow([*k,*v])
groups=defaultdict(list)
for (s,m,k),v in records.items():groups[s,m].append(v)
for key,a in sorted(groups.items()):
 t=[r[2] for r in a if r[3]=='timed']
 print(*key,len(a),sum(r[1] for r in a),len(t),round(statistics.mean(t),2))
