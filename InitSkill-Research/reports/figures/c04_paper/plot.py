from pathlib import Path
import numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
P=Path(__file__).resolve().parent
q=np.load(P/'data.npz')
c,t,z=q['C'],q['t'],q['z']
k=np.arange(501)
a=((t[:,:,None]<=k)&z[:,:,None].astype(bool)).mean(0)*100
g=100*(1-c/c[:,0:1]).mean(0)
h=(c/c[:,0:1,:1]).mean(0)
np.savetxt(P/'curves.csv',np.column_stack([k,a.T,h.T,g.T]),delimiter=',',header='OC,'+','.join(x+'_'+m for x in ['converged_pct','relative_C','gain_pct'] for m in ['Uniform','COARSE30','F','V2']),comments='',fmt='%.10g')
colors=['#687685','#8974a5','#336e93','#b64750']
labels=['Uniform','Coarse grid','Fixed formula','F + skill']
mpl.rcParams.update({'axes.linewidth':.7,'axes.axisbelow':True,'grid.color':'#ced4db','grid.linestyle':'--','grid.linewidth':.52,'font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'legend.frameon':False,'lines.linewidth':1.55})
def panel(ax,l,title):
 ax.set_title(l+'   '+title,loc='left',weight='bold',fontsize=10,pad=9);ax.grid()
def save(fig,n):
 for ext in ['png','pdf']:fig.savefig(P/f'fig{n}.{ext}',dpi=320,bbox_inches='tight',pad_inches=.055)
 plt.close(fig)
fig,(x,y)=plt.subplots(1,2,figsize=(7.65,2.32))
fig.subplots_adjust(wspace=.49)
panel(x,'A','Mean steps saved (95% CI)');panel(y,'B','Paired outcomes')
idx=np.random.default_rng(17).integers(300,size=(5000,300))
for j in range(3):
 b=t[:,j]-t[:,3];lo,hi=np.percentile(b[idx].mean(1),[2.5,97.5]);m=b.mean()
 print(j,m,lo,hi,b.max(),(b.sum()-b.max())/299)
 x.errorbar(m,2-j,xerr=[[m-lo],[hi-m]],fmt='o',color=colors[j],capsize=3)
 x.text(m,2-j+.23,f'{m:.2f}',ha='center',size=8)
 left=0
 for r,(v,col) in enumerate(zip([sum(b>0),sum(b==0),sum(b<0)],['#487895','#d8dfe5','#b75c62'])):
  y.barh(2-j,v,left=left,height=.48,color=col,label=['Faster','Tied','Slower'][r] if j==0 else None)
  y.text(left+v/2,2-j,str(v),ha='center',va='center',fontsize=7.2,color='black' if r==1 else 'white')
  left+=v
for ax in [x,y]:ax.set(yticks=[2,1,0],yticklabels=labels[:3],ylim=(-.56,2.82))
x.axvline(0,color='0.25',lw=.7);x.set(xlim=(-6,76),xlabel='Reference minus (F + skill) (OC steps)')
y.set(xlim=(0,300),xticks=[0,100,200,300],xlabel='Number of cases')
y.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.02),fontsize=7,handlelength=1,columnspacing=1)
save(fig,1)

import csv
D={(r['case'],r['method']):r for r in csv.DictReader((P/'id300_terminal_metrics.csv').open())}
E=np.loadtxt(P/'fig7_mean_compliance.csv',delimiter=',',skiprows=1)
np.testing.assert_allclose(E[:,2:4].T,h[:2,:51])
for j,m in enumerate(['uniform','coarse30','equal_mean']):
 rows=[D[i.split('/')[-1],m] for i in q['names']]
 te=np.array([int(r['T500']) for r in rows])
 ze=np.array([r['true_convergence']=='True' for r in rows])
 ce=np.array([float(r['C_final']) for r in rows])
 if j<2:
  np.testing.assert_array_equal(te,t[:,j])
  np.testing.assert_array_equal(ze,z[:,j])
  np.testing.assert_allclose(ce,c[:,j,-1])
for j in [2,3]:
 b=te-t[:,j]
 print('equal vs',j,b.mean(),np.percentile(b[idx].mean(1),[2.5,97.5]),sum(b>0),sum(b==0),sum(b<0))
ae=((te[:,None]<=k)&ze[:,None]).sum(0)
print('equal',ae[[100,200,300,500]],100*(1-ce/c[:,0,-1]).mean())
fig,((x,y),(u,v))=plt.subplots(2,2,figsize=(8,5.2))
fig.subplots_adjust(hspace=.65,wspace=.32)
panel(x,'A','Cumulative convergence');panel(y,'B','Early compliance')
panel(u,'C','Compliance gain over uniform');panel(v,'D','Extra cases converged vs. fixed')
for j in [0,1,4,2,3]:
 kw=dict(label=(labels+['Equal weights'])[j],color=(colors+['#167c65'])[j],ls=['-','-.','--','-',':'][j],lw=1.35)
 x.step(k,a[j] if j<4 else ae/3,where='post',**kw)
 y.plot(k[:51],h[j,:51] if j<4 else E[:,4],marker=['o','s','^','D','x'][j],markevery=(j+1,9),ms=3,**kw)
 if j<4:u.plot(k[60:],g[j,60:],**kw)
 if j!=2:v.step(k[60:],np.rint((a[j,60:]*3 if j<4 else ae[60:])-a[2,60:]*3),where='post',**kw)
x.set(xlim=(0,500),ylim=(0,101),ylabel='Converged (%)')
y.set(xlim=(0,50),yscale='log',ylabel='Relative compliance',ylim=(.048,1.15))
y.set_yticks([.05,.1,.2,.5,1],['0.05','0.10','0.20','0.50','1.00']);y.minorticks_off()
u.set(xlim=(60,500),ylabel='Mean gain (%)',ylim=(-.025,.56))
v.set(xlim=(60,500),ylabel='Difference (cases)')
v.axhline(0,color=colors[2],ls='--',lw=1)
for ax in [x,y,u,v]:ax.set_xlabel('Fine-grid updates')
fig.legend(*x.get_legend_handles_labels(),loc='upper center',ncol=5,fontsize=8)
save(fig,2)
# Illustrate one matched case with the actual stopping times.
i=88
print(q['names'][i],t[i],c[i,:,-1],c[i,:,0])
fig,axes=plt.subplots(1,4,figsize=(7.6,1.85))
fields=np.load(P/'examples'/(q['names'][i].split('/')[-1]+'.npz'))['fields']
for j,ax in enumerate(axes):
 ax.imshow(np.hstack([fields[2*j],np.ones((64,3))*0,fields[2*j+1]]),cmap='gray_r',vmin=0,vmax=1,origin='lower')
 ax.set(xticks=[],yticks=[],xlabel=f'{t[i,j]} updates')
 ax.set_title(labels[j],color=colors[j],weight='bold',fontsize=10)
save(fig,0)
# Four paired cases selected for readable load paths and varied rankings.
ids=[220,88,109,45]
fig=plt.figure(figsize=(9.6,5.24))
left=.081;dx=.103;gap=.023;step=.223
for r,i in enumerate(ids):
 name=q['names'][i].split('/')[-1]
 data=np.load(P/'examples'/(name+'.npz'))
 assert z[i].all() and data['fields'].shape==(8,64,64)
 y=.715-r*step
 fig.text(.036,y+.108,'ABCD'[r],weight='bold',size=12,ha='center')
 fig.text(.036,y+.067,name[-6:],size=8,ha='center')
 for j,img in enumerate(data['fields']):
  m=j//2
  x=left+dx*j+gap*m
  ax=fig.add_axes([x,y,.098,.098*9.6/5.24])
  ax.imshow(img,cmap='gray_r',vmin=0,vmax=1,origin='lower',extent=[0,64,0,64],interpolation='nearest')
  ax.set(xticks=[],yticks=[],xlim=(0,64),ylim=(0,64))
  for s in ax.spines.values():s.set_color(colors[m]);s.set_linewidth(.85)
  if j==0:
   for key,sym,col in [('loads','o','#c43e4d'),('supports','^','#008472')]:
    a,b=data[key].T
    ax.scatter(a,b,s=21,marker=sym,facecolor=col,edgecolors='white',linewidths=.52,clip_on=False,zorder=5)
  if r==0:
   ax.set_title(['Initial','Final'][j%2],fontsize=8.6,pad=4)
   if j%2==0:fig.text(x+.1005,.956,labels[m],ha='center',weight='bold',color=colors[m],size=11)
  if j%2==0:
   best=t[i,m]==t[i].min()
   fig.text(x+.1005,y-.027,f'{t[i,m]} OC',ha='center',weight='bold' if best else 'normal',fontsize=8.8,color=colors[m] if best else '#354353')
save(fig,3)

# Published project aggregates have no recoverable per-case histories here.
fig,axs=plt.subplots(1,3,figsize=(8.1,3.05),sharey=True)
fig.subplots_adjust(wspace=.20,left=.19)
names=['F + skill','Fixed formula','Equal weights','Coarse grid','Yu CNN','Uniform','Geometric paths','Stress paths','Meta (10)','Meta (5)','Ulu PCA','Wang PCA']
vals=[[185.70,290,.269],[189.71,288,.272],[191.88,284,.202],[213.30,278,.048],[239.43,270,-.083],[243.78,271,0],[249.54,262,.119],[256.87,259,-.307],[273.88,256,-.335],[274.77,255,-.309],[360.33,166,-8.692],[360.52,178,-6.631]]
for j,ax in enumerate(axs):
 panel(ax,'ABC'[j],['Mean updates','Converged / 300','Gain (%)'][j])
 ax.axvline(vals[5][j],ls='--',color='#899baa',lw=1)
 for i,row in enumerate(vals):
  col={0:colors[3],1:colors[2],2:'#167c65',3:colors[1]}.get(i,colors[0])
  ax.scatter(row[j],-i,s=17,color=col)
 ax.set_yticks(-np.arange(len(names)),names)
 if j==2:
  ax.set_xscale('symlog',linthresh=.4)
  ax.set_xticks([-8,-2,-.4,0,.3],['−8','−2','−0.4','0','0.3'])
save(fig,4)
learn=np.load(P/'learned.npz')
phys=np.load(P/'physical.npz')
assert np.array_equal(q['names'],learn['names'])
np.testing.assert_allclose(learn['uniform'],c[:,0],rtol=1e-6)
fig,axes=plt.subplots(2,2,figsize=(8.3,5.6))
fig.subplots_adjust(hspace=.83,wspace=.32)
for row,(dataset,groups) in enumerate([(learn,[('ulu','Ulu PCA'),('wang','Wang PCA'),('cnn','Yu CNN'),('meta','Meta (10)'),('early','Meta (5)')]),(phys,[('PG1','Geometric paths'),('COARSE30_MPC','Coarse grid'),('STRESS_TRAJ_B025','Stress paths')])]):
 x,y=axes[row]
 panel(x,'AC'[row],'Cumulative convergence')
 panel(y,'BD'[row],'Compliance gain over uniform')
 series=[(name,dataset[m],dataset[m+'_t'],dataset[m+'_z']) for m,name in groups]
 series+=[(labels[j],c[:,j],t[:,j],z[:,j]) for j in [0,2,3]]
 for j,(name,cc,tt,zz) in enumerate(series):
  col=['#975b29','#7a54a5','#15977d','#627533','#ce9026'][:len(groups)]+[colors[0],colors[2],colors[3]]
  kw=dict(label=name,color=col[j],lw=1.4,ls=(['--',':','-','-.','--'][:len(groups)]+[':','--','-'])[j])
  x.step(k,((tt[:,None]<=k)&zz[:,None].astype(bool)).mean(0)*100,where='post',**kw)
  y.plot(k[60:],100*(1-cc[:,60:]/c[:,0,60:]).mean(0),**kw)
 x.set(xlim=(0,500),ylim=(0,101),xlabel='Fine-grid updates',ylabel='Converged (%)')
 y.set(xlim=(60,500),xlabel='Fine-grid updates',ylabel='Mean gain (%)')
 if not row:
  y.set_yscale('symlog',linthresh=.6)
  y.set_yticks([-30,-10,-3,-1,-.5,0,.5],['−30','−10','−3','−1','−0.5','0','0.5'])
 fig.legend(*x.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.51,[.53,.012][row]),fontsize=8,ncol=4 if not row else 6,columnspacing=1.1)
save(fig,5)
fig,axes=plt.subplots(4,7,figsize=(8.4,4.65))
fig.subplots_adjust(wspace=.075,hspace=.12)
for i,row in enumerate(np.load(P/'initials.npz')['images']):
 for j,im in enumerate(row):
  ax=axes[i,j]
  ax.imshow(im,vmin=0,vmax=1,cmap='gray_r',origin='lower',interpolation='nearest')
  ax.set(xticks=[],yticks=[])
  if i==0:ax.set_title(['Ulu PCA','Wang PCA','Yu CNN','Meta (10)','Meta (5)','Fixed','F + skill'][j],fontsize=8.5)
  if j==0:ax.set_ylabel('ABCD'[i],rotation=0,labelpad=10,weight='bold')
save(fig,6)
