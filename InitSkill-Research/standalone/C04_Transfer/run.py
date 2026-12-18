"""Paired ID/OOD/CR evaluation. No network without an explicit --env-file."""
import os,sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
import argparse,csv,hashlib,platform,time,zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from statistics import mean
from collections import Counter
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import scipy,skimage
import backend,experiment as ex
from numerics import path
from initskill.methods.report07_complete_v1.common import rows,read,dump,sha,digest,npz,MODEL
from locking import flock,LOCK_EX,LOCK_NB

BLIND,GUIDED=ex.ARMS
PANELS={'offline':['U',*ex.BASE,'equal','F'],'paired':['U','F',BLIND,GUIDED],
        'blind':['U','F',BLIND],'six':['U',*ex.BASE,'equal','F',GUIDED],
        'all':['U',*ex.BASE,'equal','F',BLIND,GUIDED]}

def setup(split,out):
    backend.configure_worker(out/'data',out)
    if split!='cr':backend.engine.SIMP=backend.benchmark.BenchmarkSIMP

def compute(i,row,out,panel,env,smoke):
    root=out/'cases'/row['source_task_id']
    result=root/'results.json'
    if result.exists():return read(result)
    names=PANELS[panel]
    m,p,fields,errors,refs,d,masks=ex.generate(row,root,out/'data')
    notes={}
    if d is not None:
        dump(root/'descriptors.json',d)
        for arm in (ex.ARMS[::-1] if i%2 else ex.ARMS):
            if arm in names:
                notes[arm]=ex.decide(arm,root,env,m,p,fields,errors,refs,d,masks)
    results={}
    for name in names[i%len(names):]+names[:i%len(names)]:
        tag=name.replace(' + ','_')
        case=root/tag
        file=case/'score.json'
        if file.exists():
            results[name]=read(file)
            continue
        r=dict(case=row['task_key'],method=name,missing_refs=','.join(errors),
               formula_variant='available_only' if errors else 'complete',
               status='initialization_failed',step=None,T500=500 if not smoke else None,
               Cend=None,seconds=None,field=None,error=errors.get(name),**notes.get(name,{}))
        if name in fields:
            x=fields[name]
            if not np.isfinite(x).all() or abs(m.physical(x).mean()-m.target)>1e-8:
                raise ValueError('Invalid starting field '+name)
            h=digest(x.tolist())
            target=case/'paths'/h/'design.npz'
            if not target.exists():npz(target,x=x,density=m.physical(x))
            solved=path(row,out/'data',case,h,2 if smoke else 500)
            ok=solved['status'] in ('converged','censored')
            if smoke and not ok:raise RuntimeError(solved['error'])
            r.update(field=h,status='smoke' if smoke else solved['status'],
                     step=solved['stop_step'],Cend=solved['C500'],error=solved['error'],
                     seconds=solved['history'][-1]['seconds'] if ok else None)
            if solved['status']=='converged':r['T500']=r['step']
        dump(file,r)
        results[name]=r
    ordered=[results[n] for n in names]
    dump(root/'results.json',ordered)
    return ordered

def summarize(out,groups,smoke):
    items=[r for g in groups for r in g]
    with (out/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in items for k in r)))
        w.writeheader()
        w.writerows(items)
    if smoke:
        print('Two-step offline smoke only. No online decisions or formal scores.')
        return
    by={g[0]['case']:{r['method']:r for r in g} for g in groups}
    stats={}
    for label,group in [('all',groups),('complete_refs',[g for g in groups if not g[0]['missing_refs']]),('missing_refs',[g for g in groups if g[0]['missing_refs']])]:
        if not group:continue
        stats[label]={}
        for j,item in enumerate(group[0]):
            a=[g[j] for g in group]
            gains=[100*(1-r['Cend']/by[r['case']]['U']['Cend']) for r in a if r['Cend'] and by[r['case']]['U']['Cend']]
            times=[r['seconds'] for r in a if r['seconds'] is not None]
            stats[label][item['method']]=dict(n=len(a),status=dict(Counter(r['status'] for r in a)),
                mean_T500=mean(r['T500'] for r in a),timed=len(times),
                mean_all_seconds=mean(times) if len(times)==len(a) else None,
                gain_pairs=len(gains),mean_gain_pct=mean(gains) if gains else None,
                actions=dict(Counter(r['action'] for r in a if 'action' in r)))
        for left,right in [('F',BLIND),('F',GUIDED),(BLIND,GUIDED)]:
            if right not in stats[label] or left not in stats[label]:continue
            pairs=[by[g[0]['case']] for g in group]
            diff=np.array([a[left]['T500']-a[right]['T500'] for a in pairs])
            ci=np.percentile(np.random.default_rng(42).choice(diff,(5000,len(diff))).mean(1),[2.5,97.5])
            delta=[100*(a[left]['Cend']-a[right]['Cend'])/a['U']['Cend'] for a in pairs
                   if all(a[k]['Cend'] for k in (left,right,'U'))]
            stats[label][right+' vs '+left]=dict(mean_steps_saved=diff.mean(),CI95=ci.tolist(),
                fewer=int(sum(diff>0)),same=int(sum(diff==0)),more=int(sum(diff<0)),
                net_converged=sum(int(a[right]['status']=='converged')-int(a[left]['status']=='converged') for a in pairs),
                gain_pairs=len(delta),gain_delta_pp=mean(delta) if delta else None)
    dump(out/'summary.json',stats)
    with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for f in ['summary.json','results.csv','config.json']:z.write(out/f,f)
    print('Return',out.with_suffix('.zip'),flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['verify','smoke','run'])
    ap.add_argument('split',choices=['id','ood','cr'])
    ap.add_argument('--panel',choices=PANELS,default='offline')
    ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--env-file',type=Path)
    ap.add_argument('--out',type=Path,default=ROOT/'runs')
    args=ap.parse_args()
    if args.workers<1:ap.error('workers must be positive')
    if args.mode!='run' and args.panel!='offline':ap.error('Only run supports online panels')
    if args.panel!='offline':
        if not args.env_file:ap.error('Specify --env-file for live inference')
        from provider import load_credentials
        load_credentials(args.env_file)
    split=args.split
    jobs=rows(ROOT/'data'/(split+'.jsonl'))
    assert len(jobs)==len({r['group_id'] for r in jobs})==len({r['task_key'] for r in jobs})==300
    smoke=args.mode=='smoke'
    out=args.out.resolve()/(split+'_'+args.panel+'_'+args.mode)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        files={str(f.relative_to(ROOT).as_posix()):sha(f) for f in [*ROOT.glob('*.py'),*(ROOT/'src').rglob('*.py'),ROOT/'skill.md',ROOT/'formula.json',ROOT/'data'/(split+'.jsonl'),ROOT/'data'/(split+'.zip')]}
        cfg=dict(split=split,panel=args.panel,mode=args.mode,model=MODEL,workers=args.workers,
            machine=hashlib.sha256(platform.node().encode()).hexdigest()[:16],cpu=platform.processor(),system=platform.platform(),
            python=sys.version,numpy=np.__version__,scipy=scipy.__version__,skimage=skimage.__version__,files=files)
        if (out/'config.json').exists() and read(out/'config.json')!=cfg:raise ValueError('Environment changed. Use a new --out directory.')
        dump(out/'config.json',cfg)
        with zipfile.ZipFile(ROOT/'data'/(split+'.zip')) as z:
            for r in jobs:
                assert r['task_key'].startswith('test_'+split+'/') and r['nx']==r['ny']==(256 if split=='cr' else 64)
                for key in ('forces','normals','target_vf'):
                    v=r['assets'][key]
                    assert v['path']=='raw/'+r['task_key']+'_'+key+'.npy'
                    f=out/'data'/v['path']
                    if not f.exists():z.extract(v['path'],out/'data')
                    if sha(f)!=v['sha256']:raise ValueError('Input mismatch')
        print(split, '300 cases verified',flush=True)
        if args.mode=='verify':return
        if smoke:jobs=jobs[:1]
        done={}
        with ProcessPoolExecutor(args.workers,initializer=setup,initargs=(split,out)) as pool:
            pending={}
            it=iter(enumerate(jobs))
            while len(done)<len(jobs):
                while len(pending)<args.workers:
                    task=next(it,None)
                    if not task:break
                    i,row=task
                    pending[pool.submit(compute,i,row,out,args.panel,args.env_file,smoke)]=i
                f=next(as_completed(pending))
                done[pending.pop(f)]=f.result()
                print(len(done),'/',len(jobs),flush=True)
        summarize(out,[done[i] for i in range(len(jobs))],smoke)
if __name__=='__main__':main()
