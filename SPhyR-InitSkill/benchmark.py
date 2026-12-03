"""Portable SPhyR initialization, OC and paired report CLI."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
import gzip
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

# Each child handles one case. Avoid nested per-process BLAS thread pools.
for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[variable] = '1'

from sphyr_init.data import DATA, ROOT, SPLITS, cases, dump, identity, physical, read
from sphyr_init.locking import flock, LOCK_EX, LOCK_NB
from sphyr_init.method import COARSE_GRID_SIZE, build_prompt
from sphyr_init.model import MODEL, Pacer, credentials, prompt_sha, request, validate_reply
from sphyr_init.report import compare, report


def load_cache():
    with gzip.open(DATA/'id300_replies.jsonl.gz', 'rt', encoding='utf-8') as stream:
        return {row['case']:row['reply'] for row in map(json.loads, stream)}


def propose(row, folder, bundled, settings, pacer, grid, guidance):
    from openai import APIError

    p, _, _ = physical(row)
    prompt = build_prompt(p, grid, guidance=guidance)
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'prompt.txt').write_text(prompt, encoding='utf-8')
    response = folder/'reply.json'
    try:
        if response.exists():
            reply = read(response)
        elif bundled is not None:
            reply = bundled
        elif settings is not None:
            reply = request(prompt, settings, pacer, grid_size=grid)
        else:
            return None
        validate_reply(reply, prompt, grid)
        dump(response,reply)
        return reply
    except APIError as error:
        dump(folder/'result.json', dict(status='reply_failed', error_type=type(error).__name__,
             http_status=getattr(error,'status_code',None)))
    except (ValueError, KeyError, TypeError) as error:
        dump(folder/'result.json', dict(status='reply_failed', detail=str(error)))
    return None


def run_case(row, folder, reply, cap, reference, grid, guidance):
    from sphyr_init.plots import draw
    from sphyr_init.solve import optimize
    import numpy as np

    p, force, fixed = physical(row)
    raw = validate_reply(reply, build_prompt(p, grid, guidance=guidance), grid)
    try:
        result = optimize(folder,p,force,fixed,cap,raw)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        result = dict(status='physics_failed', detail=str(error))
    if reference is not None and reference['status'] == 'converged' and reference['stop_step'] <= cap:
        if reference['physical_sha256'] != identity(row):
            raise ValueError('Uniform reference identity changed')
        result['uniform'] = {**reference, 'C500': reference['Cfinal'] if cap >= 500 else None}
    else:
        uniform_dir = folder/'uniform'
        if (uniform_dir/'result.json').exists():
            result['uniform'] = read(uniform_dir/'result.json')
        else:
            try:
                uniform = optimize(uniform_dir,p,force,fixed,cap)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                uniform = dict(status='physics_failed',detail=str(error))
            dump(uniform_dir/'result.json',uniform)
            result['uniform'] = uniform
    for label in ('initial','final'):
        path = folder/f'{label}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as data:
                rho = data['density'].reshape((64,64),order='F')
            title = 'Initial density' if label=='initial' else ('Converged density' if result['status']=='converged' else 'Last valid density')
            draw(folder/f'{label}.png',rho,p,title)
    dump(folder/'result.json',result)
    return result['status']


def hydrate_completed(rows, split_dir, bundled, refs, cap):
    if cap != 2000:
        return
    with ZipFile(DATA/'id300_completed_oc.zip') as archive:
        present = set(archive.namelist())
        for row in rows:
            case = row['source_task_id']
            member = f'{case}/result.json'
            folder = split_dir/'cases'/case
            if member not in present or (folder/'result.json').exists():
                continue
            reply = bundled[case]
            p, _, _ = physical(row)
            validate_reply(reply,build_prompt(p,64))
            reference = refs[case]
            if reference['physical_sha256'] != identity(row):
                raise ValueError('Bundled OC and Uniform identity mismatch')
            result = json.loads(archive.read(member))
            folder.mkdir(parents=True,exist_ok=True)
            for name in ('history.json','initial.npz','final.npz','initial.png','final.png'):
                item = f'{case}/{name}'
                if item in present:
                    (folder/name).write_bytes(archive.read(item))
            dump(folder/'reply.json',reply)
            dump(folder/'result.json',{**result,'uniform':reference,'reused_workspace_run':True})


def verify():
    spec = read(DATA/'BUNDLE.json')
    for name, expected in spec['files'].items():
        if Path(name).name != name or hashlib.sha256((DATA/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Bundled file hash differs: {name}')
    totals = {}
    with ZipFile(DATA/'physical.zip') as archive:
        for split in SPLITS:
            tasks = cases(split)
            for row in tasks:
                physical(row,archive)
            totals[split] = len(tasks)
    bundled = load_cache()
    refs = read(DATA/'id300_uniform.json')
    for row in cases('test_id300'):
        case = row['source_task_id']
        if refs[case]['physical_sha256'] != identity(row):
            raise ValueError('Uniform reference fails the physical hash check')
        if case in bundled:
            p, _, _ = physical(row)
            validate_reply(bundled[case],build_prompt(p,64))
    with ZipFile(DATA/'id300_completed_oc.zip') as archive:
        for member in archive.namelist():
            case, name = member.split('/')
            if case not in bundled or name not in ('result.json','history.json','initial.npz','final.npz','initial.png','final.png'):
                raise ValueError('Invalid cached OC member')
        counts = sum(name.endswith('/result.json') for name in archive.namelist())
    print(json.dumps(dict(splits=totals, cached_id300_replies=len(bundled), cached_id300_oc=counts),ensure_ascii=False))


def start_split(split, args):
    manifest = cases(split)
    selected = [row for row in manifest if args.case is None or row['source_task_id']==args.case]
    if not selected:
        raise ValueError(f'Case not in split: {args.case}')
    if args.limit:
        selected = selected[:args.limit]
    split_dir = args.output / split
    split_dir.mkdir(parents=True,exist_ok=True)
    config = split_dir/'CONFIG.json'
    guidance = args.skill.read_text(encoding='utf-8').strip() if args.skill else None
    if guidance and guidance.startswith('---\n'):
        _, _, guidance = guidance.split('---', 2)
        guidance = guidance.strip()
    if args.skill and not guidance:
        raise ValueError('The Skill has no layout instructions')
    spec = dict(split=split, cap=args.cap, grid=args.grid, model=MODEL, reasoning_effort='low')
    if guidance:
        spec['skill_sha256'] = prompt_sha(guidance)
    if config.exists() and read(config)!=spec:
        raise ValueError('Output already contains a different numerical configuration')
    dump(config,spec)
    use_bundled = split == 'test_id300' and args.grid == 64 and not guidance
    bundled = load_cache() if use_bundled else {}
    refs = read(DATA/'id300_uniform.json') if split == 'test_id300' else {}
    if use_bundled:
        hydrate_completed(selected,split_dir,bundled,refs,args.cap)
    settings = None if args.replay_only else credentials(args.env_file)
    pacer = Pacer(args.request_interval)
    report(split_dir, manifest, args.cap, args.grid, bool(guidance))
    with ThreadPoolExecutor(max_workers=args.api_workers) as api, ProcessPoolExecutor(max_workers=args.workers) as cpu:
        waiting_api = {}
        waiting_oc = {}
        for row in selected:
            case = row['source_task_id']
            folder = split_dir/'cases'/case
            previous = folder/'result.json'
            if previous.exists() and (read(previous)['status']!='reply_failed' or not args.retry_failed):
                continue
            if args.replay_only and case not in bundled and not (folder/'reply.json').exists():
                continue
            waiting_api[api.submit(propose, row, folder, bundled.get(case), settings, pacer,
                                   args.grid, guidance)] = row, folder
        since_report = 0
        while waiting_api or waiting_oc:
            done, _ = wait((*waiting_api,*waiting_oc),return_when=FIRST_COMPLETED)
            for f in done:
                if f in waiting_api:
                    row,folder = waiting_api.pop(f)
                    reply = f.result()
                    if reply is not None:
                        new = cpu.submit(run_case, row, folder, reply, args.cap, refs.get(row['source_task_id']),
                                         args.grid, guidance)
                        waiting_oc[new] = row['source_task_id']
                    else:
                        since_report += 1
                else:
                    case = waiting_oc.pop(f)
                    print(case,f.result(),flush=True)
                    since_report += 1
            if since_report >= 5:
                report(split_dir, manifest, args.cap, args.grid, bool(guidance))
                since_report = 0
    report(split_dir, manifest, args.cap, args.grid, bool(guidance))
    return all((split_dir/'cases'/r['source_task_id']/'result.json').exists() for r in selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest='command',required=True)
    cmds.add_parser('verify')
    status = cmds.add_parser('status')
    status.add_argument('--split',choices=SPLITS,default='test_id300')
    status.add_argument('--output',type=Path,default=ROOT/'results')
    paired = cmds.add_parser('compare', help='Compare the completed ID300 Skill and no-Skill runs')
    paired.add_argument('--skill-run', type=Path, required=True, help='Skill run --output directory')
    paired.add_argument('--bare-run', type=Path, required=True, help='No-Skill run --output directory')
    start = cmds.add_parser('start')
    start.add_argument('--split',choices=SPLITS,help='Default order: test_id300, then train1000')
    start.add_argument('--output',type=Path,default=ROOT/'results')
    start.add_argument('--case')
    start.add_argument('--limit',type=int)
    start.add_argument('--workers',type=int,default=max(1,min(5,(os.cpu_count() or 2)-1)))
    start.add_argument('--api-workers',type=int,default=8)
    start.add_argument('--request-interval',type=float,default=5)
    start.add_argument('--grid', type=int, choices=[COARSE_GRID_SIZE, 64], default=64)
    start.add_argument('--skill', type=Path, help='Inject an English 16×16 layout Skill into the prompt')
    start.add_argument('--cap', type=int, help='OC limit. Default is 500 for grid 16 and 2000 for grid 64.')
    start.add_argument('--env-file',type=Path,default=ROOT/'.env')
    start.add_argument('--replay-only',action='store_true')
    start.add_argument('--retry-failed',action='store_true')
    args = parser.parse_args()
    if args.command == 'verify':
        verify()
    elif args.command == 'compare':
        try:
            result = compare(args.skill_run/'test_id300', args.bare_run/'test_id300')
        except (ValueError, FileNotFoundError) as error:
            parser.error(str(error))
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    elif args.command == 'status':
        folder = args.output/args.split
        config = read(folder/'CONFIG.json')
        report(folder, cases(args.split), config['cap'], config['grid'], bool(config.get('skill_sha256')))
    else:
        if args.skill and args.grid != COARSE_GRID_SIZE:
            parser.error('--skill requires --grid 16')
        if args.cap is None:
            args.cap = 500 if args.grid == COARSE_GRID_SIZE else 2000
        if (not 0<=args.cap<=2000 or args.workers<1 or args.api_workers<1
                or args.request_interval<0 or (args.limit is not None and args.limit<1)):
            parser.error('Invalid cap, workers, request interval or limit')
        if (args.case or args.limit) and args.split is None:
            parser.error('Specify --split when testing a single case or a small batch')
        for split in ([args.split] if args.split else ['test_id300','train1000']):
            split_dir = args.output / split
            split_dir.mkdir(parents=True, exist_ok=True)
            with (split_dir/'RUN.lock').open('a+') as lock:
                try:
                    flock(lock, LOCK_EX | LOCK_NB)
                except BlockingIOError:
                    parser.error(f'An experiment is already active for {split_dir}')
                complete = start_split(split,args)
            if not complete:
                print('Some cases are still pending; next stage has not started.',flush=True)
                break


if __name__ == '__main__':
    main()
