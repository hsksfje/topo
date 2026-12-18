"""Produce the time coverage and rerun list from the packaged CSV files."""
from summarize import data,P
import csv,math,statistics
from collections import defaultdict
records={}
def put(split,m,k,z,s,group,step):
 key=split,m,k
 assert key not in records
 t=float(s or 'nan')
 if not step:state='reference_failed'
 elif not math.isfinite(t):state='missing_elapsed' if m=='F + skill' else 'stop_mismatch'
 else:
  assert t>0 and (z or int(step)==500)
  state='timed'
 records[key]=[group,int(z),t if state=='timed' else '',state,'unverified']
for r in data('benchmark_times.csv'):
 split=r['case'].split('/')[0]
 if split=='test_id' and r['method']=='uniform':continue
 put(split,r['method'],r['case'],int(r['converged']),r['seconds'],'benchmark',r['step'])
for r in data('physical_times.csv'):
 put('test_id',{'U':'uniform','COARSE30_MPC':'coarse','PG1':'geometry','STRESS_TRAJ_B025':'stress'}[r['method']],r['case'],int(r['converged']),r['seconds'],'physical',r['step'])
for r in data('times.csv'):
 m=r['method']
 if m in ['coarse','uniform']:continue
 put('validation' if m.startswith('A') else 'test_id',{'full':'F + skill'}.get(m,m),r['case'],r['status']=='converged',r['seconds'],r['source'].split('/')[1],r['stop_step'])
for r in data('ood_coarse_times.csv'):
 put('test_ood','coarse',r['case'],r['status']=='converged',r['seconds'],'ood_archive',r['step'])
from timing_pairs import verified_times
for k,pair in verified_times().items():
 for m,r in zip(('fixed','F + skill'),pair):
  v=records['test_id',m,k]
  assert v[1]==int(r['converged'])
  v[:]=['ID300_Timing_Results',v[1],r['seconds'],'timed','ID300_F_pair']
assert len(records)==6300
with (P/'rerun.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['split','method','case','archive','converged','eligible_seconds','timing_status','same_machine'])
 for k,v in sorted(records.items()):w.writerow([*k,*v])
groups=defaultdict(list)
for (s,m,k),v in records.items():groups[s,m].append(v)
for key,a in sorted(groups.items()):
 t=[r[2] for r in a if r[3]=='timed']
 n=200 if key[0]=='validation' else 300
 assert len(a)==n
 print(*key,n,sum(r[1] for r in a),len(t),format(statistics.mean(t),'.2f') if len(t)==n else 'pending')
