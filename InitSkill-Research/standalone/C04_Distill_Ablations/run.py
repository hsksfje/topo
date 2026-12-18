"""Run frozen two-stage distillation ablations on Dev200 and ID300."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse,csv,sys,platform,zipfile,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from statistics import mean
from collections import Counter
import numpy as np
import scipy, skimage
from common import read,dump,sha,digest,MODEL
import fields as f
import distill as d
from locking import flock,LOCK_EX,LOCK_NB

ROOT=f.ROOT
def verify():
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split()
        if sha(ROOT/name)!=expected:raise ValueError('Changed file '+name)

def cached_solve(m,x,folder,cap):
    key=digest(x.tolist())
    cache=folder/'solves'/(key+'.json')
    if not cache.exists():dump(cache,f.solve(m,x,cap))
    return dict(field=key,**read(cache))

def evaluate(job):
    i,mode,out,configs,env,smoke=job
    k=str(f.A['names'][i])
    folder=out/mode/k.split('/')[1]
    report=folder/'result.json'
    if report.exists():return read(report)
    k,m,p,refs,make=f.prepare(i)
    cap=2 if smoke else 500
    designs={}
    notes={}
    if mode=='dev':
        u=float(f.A['dev_U'][i])
        for group,candidates in configs.items():
            if group=='single':continue
            for j,c in enumerate(candidates):designs[group+str(j+1)]=make(c)
    else:
        x=f.A['F'][i-200]
        designs['F']=x
        if mode=='stage1':
            for name,cfg in configs.items():designs[name]=make(cfg)
        else:
            data,masks=f.pol.describe(m,p,x,refs,f.F['formula'],None)
            dump(folder/'features.json',data)
            names=sorted(configs)
            offset=(i-200)%len(names)
            api=d.JointArk(env,1) if not smoke else None
            try:
                for name in names[offset:]+names[:offset]:
                    if smoke:
                        designs[name]=x
                        notes[name]=dict(action='fixture_keep')
                    else:
                        designs[name],notes[name]=d.online(api,folder,name,data,configs[name],m,p,x,refs,masks)
            finally:
                if api:api.close()
        u=cached_solve(m,m.initial(),folder,cap)['Cend']
    result={}
    for name,x in designs.items():
        rec=cached_solve(m,x,folder,cap)
        result[name]=dict(case=k,method=name,**rec,gain=100*(1-rec['Cend']/u),U_Cend=u,**notes.get(name,{}))
    dump(report,result)
    return result

def batch(pool,mode,out,configs,args):
    smoke=args.mode=='smoke'
    idx=range(200) if mode=='dev' else range(200,500)
    if smoke:idx=list(idx)[:2]
    active={}
    done={}
    it=iter(idx)
    while len(done)<len(idx):
        while len(active)<args.workers:
            i=next(it,None)
            if i is None:break
            active[pool.submit(evaluate,(i,mode,out,configs,args.env_file,smoke))]=i
        for job in wait(active,return_when=FIRST_COMPLETED)[0]:
            done[active.pop(job)]=job.result()
        print(mode,len(done),'/',len(idx),flush=True)
    groups=[done[i] for i in idx]
    a=[r for g in groups for r in g.values()]
    with (out/(mode+'.csv')).open('w',newline='',encoding='utf-8-sig') as file:
        w=csv.DictWriter(file,fieldnames=list(dict.fromkeys(k for r in a for k in r)))
        w.writeheader()
        w.writerows(a)
    return groups

def stats(groups):
    report={}
    for name in groups[0]:
        rows=[g[name] for g in groups]
        s=dict(n=len(rows),mean_T500=mean(r['step'] for r in rows),
               converged=sum(r['converged'] for r in rows),gain_pct=mean(r['gain'] for r in rows))
        if 'action' in rows[0]:
            delta=[g[name]['step']-g['F']['step'] for g in groups]
            s.update(actions=dict(Counter(r['action'] for r in rows)),
                     slower_rate=sum(v>0 for v in delta)/len(rows),max_extra_steps=max(0,max(delta)),
                     lost_convergence=sum(g['F']['converged'] and not g[name]['converged'] for g in groups))
        report[name]=s
    return report

def compare(groups,base,other):
    # Positive means the complete mechanism saves updates.
    a=np.array([g[other]['step']-g[base]['step'] for g in groups])
    z=sum(int(g[base]['converged'])-int(g[other]['converged']) for g in groups)
    q=mean(g[base]['gain']-g[other]['gain'] for g in groups)
    ci=np.percentile(np.random.default_rng(42).choice(a,(5000,len(a))).mean(1),[2.5,97.5])
    return dict(complete=base,comparison=other,steps_saved=a.mean(),CI95=ci.tolist(),
                net_convergence=z,gain_delta_pp=q,faster=int(sum(a>0)),tied=int(sum(a==0)),
                slower=int(sum(a<0)),meets_joint_rule=bool(a.mean()>0 and z>=0 and q>=0))

def select(candidates,dev):
    selected={}
    for name,arr in candidates.items():
        def key(j):
            s=dev[name+str(j+1)]
            return s['mean_T500'],-s['converged'],-s['gain_pct'],j
        j=0 if name=='single' else min(range(3),key=key)
        selected[name]=arr[j]
    return selected

def fixture(single):
    candidates={n:[dict(f.F,formula=dict(f.F['formula'],k=i)) for i in range(3)] for n in ['history','no_history']}
    if single:candidates['single']=[f.F]
    return candidates,dict.fromkeys(['no_actions','positive_only','reviewed'],d.source)

def study(args,out):
    smoke=args.mode=='smoke'
    if smoke:candidates,guides=fixture(args.single)
    else:
        api=d.JointArk(args.env_file,1)
        try:
            if args.stage!='two':candidates=d.stage1(api,out,args.single)
            if args.stage!='one':guides=d.stage2(api,out)
        finally:api.close()
    result=dict(mode=args.mode)
    with ProcessPoolExecutor(args.workers,initializer=f.load) as pool:
        if args.stage!='two':
            dump(out/'candidates.json',candidates)
            dev=stats(batch(pool,'dev',out,candidates,args))
            chosen=select(candidates,dev)
            dump(out/'selected.json',dict(dev=dev,chosen=chosen))
            a=batch(pool,'stage1',out,chosen,args)
            result['stage1']=dict(metrics=stats(a),comparisons=[compare(a,'history',k) for k in chosen if k!='history'])
        if args.stage!='one':
            b=batch(pool,'stage2',out,guides,args)
            result['stage2']=dict(metrics=stats(b),comparisons=[compare(b,'reviewed',k) for k in guides if k!='reviewed'],
                                versus_F=[compare(b,k,'F') for k in guides])
    if smoke:
        print('Offline fixture, two updates only. No formal results.')
        return
    dump(out/'summary.json',result)
    with zipfile.ZipFile(out.parent/(out.name+'.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for item in out.iterdir():
            if item.is_file() and item.suffix in ['.json','.md','.csv']:z.write(item,item.name)
    print('Return',out.parent/(out.name+'.zip'))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['check','smoke','run'])
    p.add_argument('--stage',choices=['one','two','both'],default='both')
    p.add_argument('--single',action='store_true',help='Include optional single strategy')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--env-file',type=Path)
    p.add_argument('--out',type=Path,default=ROOT/'runs')
    a=p.parse_args()
    if a.workers<1 or (a.stage=='two' and a.single):p.error('Invalid worker count or --single with stage two')
    verify()
    if a.mode=='check':
        expected=read(f.DATA/'checks.json')
        with ProcessPoolExecutor(a.workers,initializer=f.load) as pool:
            checked=list(pool.map(f.check,range(500)))
        dev=sum(expected['dev'][k]==h for k,h,v in checked[:200])
        ids=sum(expected['id'][k][0]==h for k,h,v in checked[200:])
        desc=sum(expected['id'][k][1]==v for k,h,v in checked[200:])
        print('Exact archived hashes: Dev F',dev,'/200; ID F',ids,'/300; ID descriptors',desc,'/300')
        if desc!=300:raise ValueError('ID descriptors differ: inspect environment before inference')
        return
    if a.mode=='run' and not a.env_file:p.error('Paid run requires --env-file')
    out=a.out.resolve()/(a.mode+'_'+a.stage+('_single' if a.single else ''))
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(mode=a.mode,stage=a.stage,single=a.single,workers=a.workers,model=MODEL,files=sha(ROOT/'SHA256SUMS'),
             python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,skimage=skimage.__version__)
    with (out/'run.lock').open('a') as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        if (out/'config.json').exists() and read(out/'config.json')!=cfg:raise ValueError('Use new --out directory')
        dump(out/'config.json',cfg)
        study(a,out)
if __name__=='__main__':main()
