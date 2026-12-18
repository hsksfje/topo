import csv,numpy as np,zipfile,json
from pathlib import Path
P=Path(__file__).resolve().parent
def data(n):return list(csv.DictReader((P/n).open()))
if __name__=='__main__':
 z=P.parents[2]/'output/ood300_FULL_all_methods_20261214.zip'
 if z.exists():
  with zipfile.ZipFile(z) as f,(P/'ood_coarse_times.csv').open('w') as out:
   w=csv.writer(out);w.writerow(['case','seconds'])
   for n in f.namelist():
    if n.endswith('/coarse30/result.json'):
     r=json.loads(f.read(n))
     if r['status']=='converged':
      v=json.loads(f.read(n.split('coarse30/')[0]+'paths/'+r['selected_path']+'/final_500.json'))
      assert v['stop_step']==r['stop_step'] and v['C500']==r['C_cap']
      w.writerow([r['case'],v['seconds']])
 def report(name,rows):
  t=np.array([float(r['seconds']) for r in rows])
  print(name,len(t),np.isfinite(t).sum(),round(np.nanmean(t),4))
 report('ood coarse',data('ood_coarse_times.csv'))
 a=data('times.csv');b=data('physical_times.csv')
 for name in ['A1','A2','A3','fixed','full','equal']:
  report(name,[r for r in a if r['method']==name and r['status']=='converged'])
 for name in ['U','PG1','COARSE30_MPC','STRESS_TRAJ_B025']:
  report(name,[r for r in b if r['method']==name and r['converged']=='1'])
 for split in ['test_id','test_ood']:
  for name in ['uniform','ulu','wang','cnn','meta','early']:
   report(split+name,[r for r in data('benchmark_times.csv') if r['method']==name and r['case'].startswith(split) and r['converged']=='1'])
 for suffix in ['030721','030900','030719','030303']:
  print(suffix,[round(float(next(r['seconds'] for r in a+b if r['method']==m and r['case'].endswith(suffix))),3) for m in ['U','COARSE30_MPC','fixed','full']])
