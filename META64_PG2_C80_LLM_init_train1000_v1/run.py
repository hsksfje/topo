#!/usr/bin/env python3
"""CPU/API pipelined Train1000 campaign; fine OC has a hard 500-step cap."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import signal
import sys
import time
import zipfile
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code/vendor')]
import runtime as rt
import methods as mt
from campaign_client import CampaignClient
from initskill.io import dump, sha, digest
import portable_lock
import continuation as cont


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def verify():
    for name,h in read(ROOT/'PACKAGE_MANIFEST.json').items():
        if sha(ROOT/name)!=h:raise ValueError('Package file changed: '+name)


def prepare():
    verify();hashes=read(ROOT/'PAYLOAD_HASHES.json')
    with zipfile.ZipFile(ROOT/'physical_inputs.zip') as z:
        assert set(z.namelist())==set(hashes)
        for name,h in hashes.items():
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            path=ROOT/'data'/name
            if not path.exists():
                b=z.read(name);assert hashlib.sha256(b).hexdigest()==h
                path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.extracting');temp.write_bytes(b);temp.replace(path)
            assert sha(path)==h,name
    print('PHYSICAL INPUTS VERIFIED; no FE/API',flush=True)


def csvwrite(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    tmp=path.with_suffix('.csv.writing')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    # The output is not read by the workers; retry common Windows reader races.
    for i in range(9):
        try:tmp.replace(path);break
        except PermissionError:
            if i==8:raise
            time.sleep(min(2,.05*2**i))


def report(out,records,methods,state,workers):
    results=[];active=[];parents=0;generations=Counter()
    requested_parents=sorted({rt.parent_for(m) for m in methods})
    proposal_methods=sorted({rt.proposal_for(m) for m in methods if rt.proposal_for(m)})
    for rec in records:
        task=rec['task_id']
        for parent in requested_parents:parents+=int((out/'parents'/task/parent/'READY.json').exists())
        for method in proposal_methods:
            p=out/'proposals'/task/method/'generation.json'
            if p.exists():generations[read(p)['status']]+=1
        for method in methods:
            folder=out/'tasks'/task/method
            if (folder/'result.json').exists():results.append(read(folder/'result.json'))
            elif (folder/'progress.json').exists():active.append(read(folder/'progress.json'))
    good={(r['task_id'],r['method']):r for r in results if r['status'] in ('converged','max_steps')}
    for r in results:
        if r['status'] not in ('converged','max_steps'):continue
        for label,reference in [('Uniform','U'),('Parent',{'U':'U','PG2':'PG2','C80':'COARSE80_MPC'}[r['parent']])]:
            ref=good.get((r['task_id'],reference))
            if ref:
                gain=100*(1-r['Cend']/ref['Cend']);both=r['status']==ref['status']=='converged';fast=r['step']<ref['step']
                r.update({f'I50_vs_{label}':100*(1-r['C50']/ref['C50']),f'I500_vs_{label}':gain,f'both_converged_{label}':both,f'faster_better1_{label}':both and fast and gain>1,f'faster_similar_{label}':both and fast and abs(gain)<1})
    counts=Counter(r['status'] for r in results);budget=read(out/'budget_status.json') if (out/'budget_status.json').exists() else dict(attempts=0,received=0)
    progress=dict(status=state,planned=len(records)*len(methods),tasks=len(records),methods=len(methods),terminal=len(results),counts=dict(counts),prepared_parents=parents,expected_parents=len(requested_parents)*len(records),generation_status=dict(generations),API_attempts=budget['attempts'],API_received=budget['received'],workers=workers,active=active,updated_unix=time.time(),diagnostic_only=read(out/'config.json')['diagnostic_only'])
    dump(out/'progress.json',progress)
    dest=out/'reports';dest.mkdir(exist_ok=True);csvwrite(dest/'results.csv',results)
    summary=[]
    for method in methods:
        rr=[r for r in results if r['method']==method and r['status'] in ('converged','max_steps')]
        s=dict(method=method,expected=len(records),valid=len(rr),converged=sum(r['status']=='converged' for r in rr),max_steps=sum(r['status']=='max_steps' for r in rr),failed=sum(r['method']==method and r['status'] not in ('converged','max_steps') for r in results))
        import statistics as st
        for label in ('Uniform','Parent'):
            pair=[r for r in rr if f'I500_vs_{label}' in r]
            s.update({f'paired_{label}':len(pair),f'mean_I50_{label}':st.fmean(r[f'I50_vs_{label}'] for r in pair) if pair else None,f'mean_I500_{label}':st.fmean(r[f'I500_vs_{label}'] for r in pair) if pair else None,f'faster_better1_{label}':sum(r[f'faster_better1_{label}'] for r in pair),f'faster_similar_{label}':sum(r[f'faster_similar_{label}'] for r in pair)})
        summary.append(s)
    csvwrite(dest/'method_summary.csv',summary)
    fmt=lambda v:'—' if v is None else f'{v:+.4f}'
    lines=['# PG2/COARSE80＋LLM新初始化：运行结果','',f"状态：{state}；结算{len(results)}/{progress['planned']}；{dict(counts)}。",'',
           '这是借鉴论文思想的本地方法。所有细网格轨迹最多500步，提前真收敛即停；到上限不算收敛。下表对Uniform与对应父方法分别做同任务配对，未齐时不作完整排名。诊断运行不作为正式效果。', '',
           '|方法|有效/任务数|真收敛|到上限|平均I500对U%|更快且改善>1%对U|更快且差异<1%对U|平均I500对父方法%|更快且改善>1%对父|更快且差异<1%对父|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in summary:lines.append(f"|{s['method']}|{s['valid']}/{s['expected']}|{s['converged']}|{s['max_steps']}|{fmt(s['mean_I500_Uniform'])}|{s['faster_better1_Uniform']}|{s['faster_similar_Uniform']}|{fmt(s['mean_I500_Parent'])}|{s['faster_better1_Parent']}|{s['faster_similar_Parent']}|")
    lines+=['','每类“更快”均要求双方真收敛、停止步严格更少。前置粗FE、父初态FE、模型等待和规则修复都不是免费的，需结合parents与requests成本记录解释。invalid/API错误不作Uniform回退，也不冒充成功LLM。']
    (dest/'REPORT_zh.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in progress.items() if k!='active'},ensure_ascii=False),flush=True)
    return progress


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['prepare','run','status','export'],default='run')
    p.add_argument('--profile',choices=['main','controlled','fixed'],default='main')
    p.add_argument('--parents',choices=['PG2','C80','both'],default='both')
    p.add_argument('--execute-api',action='store_true')
    p.add_argument('--env-file',type=Path)
    p.add_argument('--workers',type=int)
    p.add_argument('--api-workers',type=int,default=4)
    p.add_argument('--limit',type=int)
    p.add_argument('--output',type=Path)
    p.add_argument('--retry-invalid',action='store_true')
    p.add_argument('--retry-failed',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--diagnostic-fake-api',action='store_true',help='offline validation only; requires --limit<=2 and max-step52')
    p.add_argument('--max-step',type=int,choices=[52,500],default=500,help='52 is validation only')
    a=p.parse_args()
    if a.limit is not None and a.limit<1:p.error('limit must be positive')
    if a.diagnostic_fake_api and (not a.limit or a.limit>2 or a.max_step!=52 or a.execute_api):p.error('Fake API requires limit1/2, max-step52 and no execute-api')
    if a.execute_api and not a.env_file:p.error('--env-file required for paid API')
    if not 1<=a.api_workers<=32:p.error('api-workers must be1..32')
    if a.max_step==52 and not a.limit:p.error('52-step validation requires --limit')
    protocol=read(ROOT/'protocol.json');records=read(ROOT/'tasks.json')
    if a.limit:records=records[:a.limit]
    out=(a.output or ROOT/'outputs'/('train1000_500_run01' if not a.limit else f'first{a.limit}_step{a.max_step}_run01')).resolve()
    if a.stage=='status':print(json.dumps(read(out/'progress.json'),ensure_ascii=False,indent=2));return
    if a.stage=='export':
        from export_results import export
        export(out);return
    prepare()
    if a.stage=='prepare':return
    cpus=cont.available_cpus();quota=len(cpus)
    try:
        q,period=Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if q!='max':quota=min(quota,max(1,int(q)//int(period)))
    except (OSError,ValueError):pass
    maximum=max(1,quota-1);workers=a.workers or maximum
    if not 1<=workers<=maximum:p.error(f'workers must be1..{maximum}; reserve one CPU')
    cont.reserve_one_cpu(cpus)
    methods=mt.MAIN if a.profile=='main' else mt.ALL if a.profile=='controlled' else mt.BASELINES
    if a.parents!='both':methods=tuple(m for m in methods if rt.parent_for(m) in ('U',a.parents))
    requested_parents=tuple(parent for parent in ('U','PG2','C80') if parent in {rt.parent_for(m) for m in methods})
    out.mkdir(parents=True,exist_ok=True);lock=(out/'.run.lock').open('a+b');portable_lock.flock(lock,portable_lock.LOCK_EX|portable_lock.LOCK_NB)
    code_hash=digest({name:h for name,h in read(ROOT/'PACKAGE_MANIFEST.json').items() if name.endswith('.py')})
    identity=digest(dict(protocol=protocol,records=records,code_hash=code_hash,diagnostic_only=a.diagnostic_fake_api or a.max_step==52,max_step=a.max_step))
    config=dict(identity=identity,code_hash=code_hash,protocol=protocol,task_ids=[r['task_id'] for r in records],all_methods=mt.ALL,diagnostic_only=a.diagnostic_fake_api or a.max_step==52,max_step=a.max_step)
    if (out/'config.json').exists():assert read(out/'config.json')==json.loads(json.dumps(config)),'Frozen run changed; use a new output directory'
    else:dump(out/'config.json',config)
    dump(out/'LATEST_SESSION.json',dict(profile=a.profile,parents=a.parents,workers=workers,api_workers=a.api_workers,execute_API=a.execute_api,available_cpu_ids=cpus,quota=quota,started_unix=time.time()))
    if a.resume:
        (out/'PAUSE_REQUESTED').unlink(missing_ok=True)
        if a.execute_api:(out/'API_STOP_REQUESTED.json').unlink(missing_ok=True)
    if (out/'PAUSE_REQUESTED').exists():raise SystemExit('Paused; use --resume')
    def request_pause(signum,frame):
        (out/'PAUSE_REQUESTED').touch()
        print('PAUSE requested; saving checkpoints and outstanding API receipts.',flush=True)
    signal.signal(signal.SIGINT,request_pause)
    if a.execute_api:
        import importlib.util
        from api_client import read_credentials
        from urllib.parse import urlparse
        if importlib.util.find_spec('openai') is None:raise SystemExit('Install the declared environment before API execution')
        credential_check=read_credentials(a.env_file.resolve())
        if urlparse(credential_check['MODEL_API_BASE_URL']).hostname!=protocol['API']['provider_host']:raise ValueError('Unexpected provider host')
        del credential_check
    client=CampaignClient(out,protocol['API'],a.env_file.resolve()) if a.execute_api else None
    pending_cpu={};pending_api={};ready=deque();prep_iter=iter(records);last_report=0.;prep_done=0
    def mark(rec,method,status,error):
        folder=out/'tasks'/rec['task_id']/method;dump(folder/'result.json',dict(task_id=rec['task_id'],method=method,status=status,error=str(error),identity=identity))
    def needs(rec,method):
        path=out/'tasks'/rec['task_id']/method/'result.json'
        if not path.exists():return True
        status=read(path)['status']
        if status in ('converged','max_steps'):return False
        if not (a.retry_failed or a.retry_invalid):return False
        path.replace(path.with_name(f'previous_result_{time.time_ns()}.json'));return True
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as cpu, ThreadPoolExecutor(max_workers=a.api_workers) as api:
        def fill():
            while len(pending_cpu)<workers and not (out/'PAUSE_REQUESTED').exists():
                if ready:
                    rec,method=ready.popleft();future=cpu.submit(rt.run_numeric,rec,method,str(out),protocol,identity,a.max_step);pending_cpu[future]=('numeric',rec,method)
                else:
                    try:rec=next(prep_iter)
                    except StopIteration:break
                    pending_cpu[cpu.submit(rt.prepare_task,rec,str(out),protocol,identity,requested_parents)]=('prepare',rec,None)
        try:
            fill()
            while pending_cpu or pending_api or ready:
                paused=(out/'PAUSE_REQUESTED').exists()
                done,_=wait(list(pending_cpu)+list(pending_api),timeout=2,return_when=FIRST_COMPLETED)
                for future in done:
                    if future in pending_cpu:
                        kind,rec,method=pending_cpu.pop(future)
                        try:result=future.result()
                        except Exception as exc:
                            if kind=='numeric':mark(rec,method,'failed_worker',exc);continue
                            result=dict(available=[],errors={parent:dict(error=str(exc)) for parent in ['U','PG2','C80']})
                        if kind=='prepare':
                            prep_done+=1
                            for method in methods:
                                if not needs(rec,method):continue
                                parent=rt.parent_for(method)
                                if parent not in result['available']:
                                    if not paused:mark(rec,method,'failed_preparation',result['errors'].get(parent,'parent not ready'))
                                    continue
                                proposal=rt.proposal_for(method)
                                if proposal:
                                    key=(rec['task_id'],proposal)
                                    if key not in {v[0] for v in pending_api.values()}:
                                        if client is not None or a.diagnostic_fake_api:
                                            f=api.submit(rt.generate,rec,proposal,str(out),protocol,client,identity,a.retry_invalid,a.diagnostic_fake_api);pending_api[f]=(key,rec,[method])
                                        else:
                                            gen=out/'proposals'/rec['task_id']/proposal/'generation.json'
                                            if gen.exists() and read(gen)['status']=='valid':ready.append((rec,method))
                                    else:
                                        for item in pending_api.values():
                                            if item[0]==key:item[2].append(method);break
                                else:ready.append((rec,method))
                        else:print(rec['task_id'],method,result['status'],flush=True)
                    else:
                        key,rec,dependents=pending_api.pop(future)
                        if future.cancelled():continue
                        try:g=future.result()
                        except InterruptedError:continue
                        except Exception as exc:g=dict(status='invalid',error=str(exc))
                        if g['status']=='valid':
                            for method in dependents:ready.append((rec,method))
                        else:
                            for method in dependents:mark(rec,method,'invalid_initializer',g.get('error','invalid LLM proposal'))
                if paused:
                    ready.clear()
                    for future in list(pending_api):future.cancel()
                    # Running requests persist their receipts before ending; queued
                    # calls check PAUSE before making a request.
                else:fill()
                if time.monotonic()-last_report>=20:
                    report(out,records,methods,'paused' if paused else 'running',workers);last_report=time.monotonic()
        except BaseException:
            (out/'PAUSE_REQUESTED').touch()
            for future in list(pending_cpu)+list(pending_api):future.cancel()
            raise
    final=report(out,records,methods,'paused' if (out/'PAUSE_REQUESTED').exists() else 'finished',workers)
    lock.close()
    if final['terminal']!=final['planned'] or any(k not in ('converged','max_steps') and n for k,n in final['counts'].items()):raise SystemExit(2)


if __name__=='__main__':
    mp.freeze_support();main()
