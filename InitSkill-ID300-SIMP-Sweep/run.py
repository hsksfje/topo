"""Run the 125-profile ID300 launch-parameter sweep with CPU multiprocessing."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
import gzip
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import time

for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'

import numpy as np

from hold_report import load_reference, profile_ids, publish_hold
from locking import LOCK_EX, LOCK_NB, flock
from physics import mesh
from report import BASELINE, publish
from storage import dump, save_npz, sha
from sweep_kernel import BUDGET, C, COARSE_WEIGHT, FE, run_job, worker_init

PACKAGE=Path(__file__).resolve().parent
BUNDLE=PACKAGE/'data'
PRIORITY={'single_parameter':0,'legacy_control':1,'full_grid':2,'reuse_baseline':3}
LEGACY_KERNEL_HASHES={
    '8f1703645684935df5b017d5b3793f045e258b1dd4370674b47c9140f2b88e97',
    '9c91484344108527f6dfd80ef0d205292275eb958d1b104f82d59c2cd6cddb66',
}


def visible_workers():
    count=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (
        getattr(os,'process_cpu_count',os.cpu_count)() or 1)
    return min(count,61) if os.name=='nt' else count


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_data():
    metadata=read(BUNDLE/'BUNDLE.json')
    for name,h in metadata['hashes'].items():
        if sha(BUNDLE/name)!=h:
            raise ValueError('Frozen package changed: '+name)
    with gzip.open(BUNDLE/'cases.json.gz','rt',encoding='utf-8') as f:
        cases=json.load(f)
    with (BUNDLE/'profiles.csv').open(newline='',encoding='utf-8-sig') as f:
        profiles=[dict(id=row['profile_id'],penal=float(row['launch_penal']),rmin=float(row['launch_rmin']),
                       move=float(row['launch_move']),launch_updates=int(row['launch_updates']),
                       scope=row['scope'],priority=row['run_priority'],legacy_profile=row['legacy_profile'])
                  for row in csv.DictReader(f)]
    if len(cases)!=300 or len({r['group_id'] for r in cases})!=300:
        raise ValueError('Expected 300 independent original physical groups')
    if len(profiles)!=125 or len({(p['penal'],p['rmin'],p['move']) for p in profiles})!=125:
        raise ValueError('Expected 125 unique profiles')
    baseline=next(p for p in profiles if p['id']==BASELINE)
    if tuple(baseline[k] for k in ('penal','rmin','move','launch_updates'))!=(3.,2.5,.2,0):
        raise ValueError('Baseline profile is inconsistent')
    return cases,profiles,metadata


def setup_inputs(out,cases,meta):
    root=out/'inputs'
    marker=root/'READY.json'
    if marker.is_file():
        if read(marker)!=meta:
            raise ValueError('A different input dataset is already staged')
        return
    domain=root/'64x64.npz'
    if not domain.is_file():
        save_npz(domain,**dict(zip(('nodes','cells','centers'),mesh(64,64))))
    for row in cases:
        folder=root/row['case_id']
        folder.mkdir(parents=True,exist_ok=True)
        dest=folder/'domain.npz'
        if not dest.exists():
            try:
                os.link(domain,dest)
            except OSError:
                shutil.copyfile(domain,dest)
        task=dict(schema='initskill-isotropic-task-v1',task_id=row['case_id'],
                  elements_xy=[64,64],volume_fraction=row['VF'])
        dump(folder/'task.json',task)
        force=np.zeros(2*65*65)
        for dof,value in row['forces']:
            force[dof]=value
        save_npz(folder/'boundary_conditions.npz',force=force,fixed_dofs=np.array(row['fixed'],dtype=int))
    dump(marker,meta)


def database(out):
    db=sqlite3.connect(out/'sweep.sqlite')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=NORMAL')
    db.execute('CREATE TABLE IF NOT EXISTS outcomes (profile TEXT, idx INTEGER, arm TEXT, result TEXT, curve BLOB, '
               'PRIMARY KEY(profile,idx,arm)) WITHOUT ROWID')
    return db


def configure(out,meta,cap,part=None,reference_file=None):
    config=dict(dataset=meta,cap=cap,prefix_rule='initial-50-update-launch-then-common',
                budget_FE=BUDGET,coarse_weight=COARSE_WEIGHT,
                kernel_sha256={name:sha(PACKAGE/name) for name in ('sweep_kernel.py','physics.py','solver.py')})
    if part:
        config.update(prefix_rule='replay-50-then-hold-launch-to-stop',part=part,
                      historical_reference_sha256=sha(reference_file))
    file=out/'CONFIG.json'
    if file.is_file():
        saved=read(file)
        if saved==config:
            return
        if not part and saved.get('kernel_sha256',{}).get('sweep_kernel.py') in LEGACY_KERNEL_HASHES:
            previous=dict(config['kernel_sha256'])
            previous['sweep_kernel.py']=saved['kernel_sha256']['sweep_kernel.py']
            if saved==dict(config,kernel_sha256=previous):
                return
        raise ValueError('Existing output belongs to a different data/kernel/cap configuration')
    dump(file,config)


def audit_baselines(out,cases,profiles):
    import zlib
    baseline=next(p for p in profiles if p['id']==BASELINE)
    worker_init(BUNDLE,out)
    verified=[]
    for i in (0,17,100):
        for arm in ('U','S'):
            _,_,_,result,curve=run_job(i,arm,baseline,50,100)
            if result is None or result['status']=='failed':
                raise ValueError(f'Archived baseline replay failed for {cases[i]["case_id"]}/{arm}')
            trajectory=np.frombuffer(zlib.decompress(curve),dtype='<f8').reshape(-1,7)
            archived=cases[i]['baseline'][arm]['compliance_history'][:51]
            delta=np.max(np.abs(trajectory[:,C]/archived-1))
            if delta>1e-7:
                raise ValueError(f'Archived baseline replay mismatch: relative difference {delta}')
            verified.append(dict(case=cases[i]['case_id'],arm=arm,relative_C_difference=float(delta)))
    signal.signal(signal.SIGINT,signal.default_int_handler)
    dump(out/'BASELINE_AUDIT.json',dict(verified=verified))
    print(f'Archived C0–C50 verified for {len(verified)} paths',flush=True)


def equivalent_skill(result,curve,case):
    """Reuse an identical U density trajectory and reapply Skill's launch costs."""
    import zlib
    s=case['baseline']['S']
    extra=s['setup_fine_FE']+COARSE_WEIGHT*s['setup_coarse_FE']
    out=dict(**result)
    out.update(actual_method=s['method'],setup_eqFE=extra,total_eqFE=result['FE']+extra,
               archived_policy_seconds=s['policy_seconds'],solver_reused=True)
    if result['C_FE501'] is not None:
        a=np.frombuffer(zlib.decompress(curve),dtype='<f8').reshape(-1,7)[result['common_metrics_from']:]
        values=a[a[:,FE]<=BUDGET-extra+1e-9,C]
        out['C_total_eqFE501']=float(values[-1]) if len(values) else None
    return out


def select(profiles,ids,smoke):
    if smoke:
        ids='S025,S062,S068'
    choices=set(ids.split(',')) if ids else {p['id'] for p in profiles}
    unknown=choices-{p['id'] for p in profiles}
    if unknown:
        raise ValueError('Unknown profile: '+', '.join(sorted(unknown)))
    return sorted((p for p in profiles if p['id'] in choices and p['id']!=BASELINE),
                  key=lambda p:(PRIORITY[p['priority']],p['id']))


def sweep(out,db,cases,profiles,args,references=None):
    hold=args.hold_part is not None
    if hold:
        ids=set(profile_ids(profiles,args.hold_part))
        part_profiles=[dict(p,hold=True) for p in profiles if p['id'] in ids]
        requested=args.profiles
        if args.command=='smoke' and not requested:
            same_radius=next(p['id'] for p in part_profiles if p['rmin']==2.5)
            other_radius=next(p['id'] for p in part_profiles if p['rmin']!=2.5)
            requested=f'{same_radius},{other_radius}'
        selected=select(part_profiles,requested,False)
    else:
        selected=select(profiles,args.profiles,args.command=='smoke')
    cap=70 if args.command=='smoke' else 500
    limit=args.limit_cases or (2 if args.command=='smoke' else 300)
    workers=args.workers
    pending_limit=3*workers
    same={i for i,c in enumerate(cases)
          if c['baseline']['U']['source_x_sha256']==c['baseline']['S']['source_x_sha256']
          and (not hold or all(c['baseline']['U'][key]==c['baseline']['S'][key]
                               for key in ('setup_fine_FE','setup_coarse_FE')))}
    completed={(p,i,a) for p,i,a in db.execute('SELECT profile,idx,arm FROM outcomes')}
    remaining=[(i,a,p) for p in selected for i in range(limit) for a in ('U','S')
               if (p['id'],i,a) not in completed and (a!='S' or i not in same)]
    goal=len(selected)*limit*2
    done=sum((p['id'],i,a) in completed for p in selected for i in range(limit) for a in ('U','S'))
    jobs=iter(remaining)
    started=time.monotonic()
    request=out/'PAUSE_REQUESTED'
    request.unlink(missing_ok=True)
    outstanding={}
    stopped=False

    def request_pause(*_):
        nonlocal stopped
        if not stopped:
            stopped=True
            request.touch()
            print('Pause requested; active paths will checkpoint at the next safe boundary.',flush=True)

    def enqueue(pool):
        if not request.is_file():
            job=next(jobs,None)
            if job is not None:
                index,arm,profile=job
                reference=references[profile['id']][cases[index]['case_id']][arm]['C50_launch'] if hold else None
                future=pool.submit(run_job,index,arm,profile,cap,args.checkpoint_every,reference)
                outstanding[future]=job

    def progress(state):
        total_saved=db.execute('SELECT count(*) FROM outcomes').fetchone()[0]
        dump(out/'STATUS.json',dict(state=state,scoped_settled=done,scoped_expected=goal,
                                    all_saved=total_saved,all_expected=len(part_profiles)*600 if hold else 74400,workers=workers,
                                    active_jobs=len(outstanding),elapsed_seconds=time.monotonic()-started,
                                    validation_only=cap!=500))

    old_handler=signal.signal(signal.SIGINT,request_pause)
    try:
        print(f'{done}/{goal} requested trajectories settled; {len(remaining)} new numerical jobs; workers={workers}',flush=True)
        progress('running')
        if remaining:
            ctx=multiprocessing.get_context('spawn')
            with ProcessPoolExecutor(max_workers=workers,mp_context=ctx,initializer=worker_init,
                                     initargs=(BUNDLE,out)) as pool:
                for _ in range(min(len(remaining),pending_limit)):
                    enqueue(pool)
                while outstanding:
                    ready,_=wait(outstanding,return_when=FIRST_COMPLETED)
                    cleanup=[]
                    for future in ready:
                        outstanding.pop(future)
                        i,arm,profile,result,curve=future.result()
                        if result is not None:
                            db.execute('INSERT INTO outcomes VALUES(?,?,?,?,?)',
                                       (profile,i,arm,json.dumps(result,allow_nan=False),curve))
                            cleanup.append((profile,i,arm))
                            done+=1
                            if arm=='U' and i in same and (profile,i,'S') not in completed:
                                value=equivalent_skill(result,curve,cases[i])
                                if hold and value.get('C50_launch') is not None:
                                    archived=references[profile][cases[i]['case_id']]['S']['C50_launch']
                                    delta=abs(value['C50_launch']/archived-1)
                                    if delta>1e-7:
                                        raise ArithmeticError(f'Archived C50 mismatch on reused Skill path {profile}/{i}')
                                    value.update(C50_reference=archived,C50_relative_error=delta)
                                db.execute('INSERT INTO outcomes VALUES(?,?,?,?,?)',
                                           (profile,i,'S',json.dumps(value,allow_nan=False),curve))
                                done+=1
                        enqueue(pool)
                    db.commit()
                    # Once a result is committed, its active checkpoint is expendable.
                    for profile,i,arm in cleanup:
                        (out/'checkpoints'/profile/f"{cases[i]['case_id']}_{arm}.npz").unlink(missing_ok=True)
                    if done%20<len(cleanup)*2 or not outstanding:
                        progress('pausing' if request.is_file() else 'running')
                        print(f'{done}/{goal} settled',flush=True)
        status='paused' if request.is_file() else 'complete_for_scope'
        progress(status)
        if hold:
            publish_hold(out,db,cases,part_profiles,references)
        else:
            publish(out,db,cases,profiles,cap)
    except BaseException:
        progress('interrupted')
        raise
    finally:
        signal.signal(signal.SIGINT,old_handler)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command',choices=('run','verify','audit','smoke','status','pause','report'))
    cli.add_argument('--output',type=Path)
    cli.add_argument('--hold-part',choices=('A','B'),help='Keep the launch parameters and run this half')
    cli.add_argument('--hold-reference',type=Path,help='Local archive of C50 and old outcomes for this half')
    cli.add_argument('--workers',type=int,default=visible_workers())
    cli.add_argument('--profiles',help='Comma-separated profile IDs')
    cli.add_argument('--limit-cases',type=int)
    cli.add_argument('--checkpoint-every',type=int,default=50)
    args=cli.parse_args()
    if (args.workers<1 or args.checkpoint_every<10 or os.name=='nt' and args.workers>61
            or args.limit_cases is not None and not 1<=args.limit_cases<=300):
        cli.error('Invalid worker count, checkpoint interval or case limit')
    if args.hold_reference and not args.hold_part:
        cli.error('--hold-reference requires --hold-part')
    if args.hold_part:
        mode='smoke_hold' if args.command=='smoke' else 'results_hold'
        default_dir=f'{mode}_{args.hold_part}'
    else:
        default_dir='smoke_results' if args.command=='smoke' else 'results'
    out=(args.output or PACKAGE/default_dir).resolve()
    if args.command=='status':
        file=out/'STATUS.json'
        print(read(file) if file.is_file() else {'state':'not_started'})
        return
    if args.command=='pause':
        if not out.is_dir():
            cli.error('Output directory does not exist')
        (out/'PAUSE_REQUESTED').touch()
        return
    cases,profiles,meta=load_data()
    references=None
    reference_file=None
    if args.hold_part:
        if args.command=='audit':
            cli.error('Use smoke to audit the replay for a hold part')
        reference_file=args.hold_reference or BUNDLE/f'hold_{args.hold_part.lower()}.json.gz'
        references=load_reference(reference_file,args.hold_part,cases,profiles,meta)
    if args.command=='verify':
        print(f'Verified {len(cases)} original cases, {meta["start_fields"]} frozen field records and {len(profiles)} profiles')
        if references is not None:
            print(f'Part {args.hold_part}: {len(references)} profiles, {2*len(cases)*len(references)} archived C50 values')
        return
    out.mkdir(parents=True,exist_ok=True)
    with (out/'RUN.lock').open('a+') as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        if args.command=='report':
            cap=read(out/'CONFIG.json')['cap']
            saved_part=read(out/'CONFIG.json').get('part')
            if saved_part!=args.hold_part:
                cli.error('Output belongs to a different sweep mode or part')
            if args.hold_part and sha(reference_file)!=read(out/'CONFIG.json')['historical_reference_sha256']:
                cli.error('Historical reference differs from the one used to run this output')
            with database(out) as db:
                if args.hold_part:
                    publish_hold(out,db,cases,[p for p in profiles if p['id'] in references],references)
                else:
                    publish(out,db,cases,profiles,cap)
            return
        cap=70 if args.command=='smoke' else 500
        configure(out,meta,cap,args.hold_part,reference_file)
        setup_inputs(out,cases,meta)
        if args.command=='audit':
            audit_baselines(out,cases,profiles)
            return
        with database(out) as db:
            sweep(out,db,cases,profiles,args,references)


if __name__=='__main__':
    multiprocessing.freeze_support()
    main()
