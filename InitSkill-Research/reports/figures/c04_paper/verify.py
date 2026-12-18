"""Verify the paired evidence and action replacement results without solver calls."""
import csv
import numpy as np
from pathlib import Path
p=Path(__file__).resolve().parent
q=np.load(p/'data.npz')
z,t,c=q['z'],q['t'],q['C']
g=100*(1-c[:,:,-1]/c[:,0:1,-1])
rows=list(csv.DictReader((p/'paired.csv').open()))
assert [r['case'] for r in rows]==list(q['names'])
act=np.array([r['action'] for r in rows])
for j,name in enumerate(['U','COARSE30_MPC','F','V2']):
 for typ,x in [('steps',t),('conv',z),('gain',g)]:
  np.testing.assert_allclose(x[:,j],[float(r[name+'_'+typ]) for r in rows],atol=1.e-8)
 print(name,t[:,j].mean(),z[:,j].sum(),g[:,j].mean())
for a in np.unique(act):
 m=act==a
 print(a,m.sum(),(t[m,2]-t[m,3]).sum(),'replay',*[np.where(m,x[:,2],x[:,3]).mean() if x is not z else np.where(m,x[:,2],x[:,3]).sum() for x in (t,z,g)])
A=np.loadtxt(p/'curves.csv',delimiter=',',skiprows=1)
print('peak convergence gap',np.flatnonzero(np.rint((A[:,4]-A[:,1])*3)==64))
