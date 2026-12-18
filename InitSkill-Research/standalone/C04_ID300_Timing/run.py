"""Offline, paired ID300 timings. No model requests or cached solver outcomes."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key] = '1'

import argparse
import csv
import hashlib
import json
import math
import platform
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean
import scipy
import numpy as np
from inputs import ROOT, METHODS, load, validate, check_initial, sha
from solver import measure, _record, converged

def start_worker():
    global data, rows
    data, rows = load()
    model, x = validate(data, rows, 122, 0)
    ev = measure(model, x)
    check_initial(122,0,ev['compliance'],rows)
    measure(model, model.update(x, ev))

def run_one(i,j,check):
    model,x = validate(data,rows,i,j)
    ref = rows[2*i+j]
    history = []
    start = time.perf_counter()
    for step in range(1 if check else 501):
        if step:
            prev, old = x, ev['compliance']
            x = model.update(prev,ev)
        ev = measure(model,x)
        history.append(_record(step,ev,x,prev,old) if step else _record(0,ev))
        success = converged(history,model.target)
        if success:
            break
    elapsed = time.perf_counter()-start
    c0 = history[0]['compliance']
    error = check_initial(i,j,c0,rows)
    match = (step==int(ref['reference_step']) and success==bool(int(ref['reference_converged']))
             and math.isclose(ev['compliance'],float(ref['reference_Cend']),rel_tol=1e-6))
    return dict(case=ref['case'],method=METHODS[j],field_sha256=ref['field_sha256'],
                seconds=elapsed,step=step,converged=success,FE=len(history),C0=c0,
                Cend=float(ev['compliance']),C0_relative_error=error,reference_match=match)

def pair(i,check):
    # Alternate which method goes first. Identical fields are evaluated twice.
    return [run_one(i,j,check) for j in (i%2,1-i%2)]

def save(path,obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    temp.replace(path)

def environment(args):
    cpu = platform.processor() or platform.machine()
    if sys.platform.startswith('linux') and Path('/proc/cpuinfo').exists():
        cpu = next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                    if line.startswith('model name')),cpu)
    return dict(machine=hashlib.sha256(socket.gethostname().encode()).hexdigest()[:16],
                cpu=cpu,logical_cpus=os.cpu_count(),system=platform.platform(),
                python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                workers=args.workers,threads_per_worker=1,mode=args.mode,
                files={n:sha(n) for n in ('run.py','inputs.py','solver.py','inputs.npz','manifest.csv')})

def avg(values):
    return mean(values) if values else None

def summarize(pairs,out):
    records = [r for p in pairs for r in p]
    with (out/'results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = dict(pairs=len(pairs),reference_mismatches=sum(not r['reference_match'] for r in records))
    for method in METHODS:
        a = [r for r in records if r['method']==method]
        times = [r['seconds'] for r in a if r['converged']]
        summary[method] = dict(converged=len(times),mean_capped_steps=mean(r['step'] for r in a),
                               mean_converged_seconds=avg(times),mean_all_seconds=mean(r['seconds'] for r in a))
    paired = [{r['method']:r for r in p} for p in pairs]
    common = [p for p in paired if all(r['converged'] for r in p.values())]
    summary['both_converged'] = len(common)
    for name,group in [('common',common),('all',paired)]:
        summary[name+'_mean_seconds_saved_by_skill'] = avg([p['F']['seconds']-p['F + skill']['seconds'] for p in group])
    save(out/'summary.json',summary)
    print(json.dumps(summary,indent=2))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['check','smoke','full'])
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.workers<1:
        parser.error('--workers must be positive')
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split()
        if sha(name)!=digest:
            raise ValueError('File changed: '+name)
    indices=[122] if args.mode=='smoke' else list(range(300))
    check=args.mode=='check'
    out=args.out or ROOT/('results_'+args.mode)
    out.mkdir(parents=True,exist_ok=True)
    config=environment(args)
    config_path=out/'environment.json'
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf8'))!=config:
        raise SystemExit('Environment or inputs changed. Use --out with a new directory.')
    save(config_path,config)
    done={}
    for i in indices:
        path=out/f'pair_{i:03d}.json'
        if not check and path.exists():
            done[i]=json.loads(path.read_text(encoding='utf8'))
    print(f'{len(done)} pairs resumed, {len(indices)-len(done)} pending',flush=True)
    if len(done)<len(indices):
        with ProcessPoolExecutor(args.workers,initializer=start_worker) as pool:
            jobs={pool.submit(pair,i,check):i for i in indices if i not in done}
            for future in as_completed(jobs):
                i=jobs[future]
                done[i]=future.result()
                if not check:
                    save(out/f'pair_{i:03d}.json',done[i])
                if len(done)%10==0 or len(done)==len(indices):
                    print(f'{len(done)}/{len(indices)} pairs completed',flush=True)
    if check:
        print('600 initial fields verified. Max relative C0 error:',
              max(r['C0_relative_error'] for p in done.values() for r in p))
    else:
        summarize([done[i] for i in indices],out)

if __name__=='__main__':
    main()
