"""Replay winner selection in a returned run while keeping its 30-step feedback."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import os
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'src'))
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np

from dataset import bundled, materialize
from experiment import measured, missing, shortlist_losing_fe, shortlist_winner
from initskill.methods.report07_complete_v1.common import digest, dump, read, sha
from locking import LOCK_EX, LOCK_NB, flock
from migration import case_identity
from numerics import CAP, PREFIX, PROTOCOL, path
from results import report
from run import bind, worker_default
from resume_return import archive_sha


def selection_run(args):
    out = args.out.resolve()
    splits = bundled(ROOT/'data')
    rows = {r['source_task_id']: r for r in splits['valid100']}
    arms = args.arm or ['p0_1', 'llm_fe']
    if len(set(arms)) != len(arms) or any(not re.fullmatch(r'[a-zA-Z0-9_]+', arm) for arm in arms):
        raise ValueError('Expected distinct archived arm names')

    with ZipFile(args.archive) as archive:
        names = set(archive.namelist())
        roots = {n.removesuffix('RUN.json') for n in names
                 if n.count('/') == 1 and n.endswith('/RUN.json')}
        if len(roots) != 1:
            raise ValueError('Expected one archived run')
        root, = roots

        def archived(name):
            return json.loads(archive.read(root+name))

        config = archived('RUN.json')
        if (config.get('fixture') or config['cap'] != CAP or config['protocol'] != PROTOCOL.json()
                or config['bundle'] != sha(ROOT/'data'/'SHA256.json')):
            raise ValueError('Archive uses different experimental inputs or numerical protocol')
        source_step = config.get('selection_step', PREFIX)
        identity = dict(archive_sha256=archive_sha(args.archive), source_step=source_step,
                        selection_step=args.selection_step, feedback_steps=PREFIX, arms=arms,
                        cases=sorted(rows), added_model_requests=0)
        bind(out/'RESELECT.json', identity)
        members = {}
        for name in names:
            if name.startswith(root+'valid/cases/') and '/paths/' in name:
                members.setdefault(name.rsplit('/', 1)[0], []).append(name)
        runs, finals, new_paths = [], {}, {}
        for case, row in sorted(rows.items()):
            base = f'valid/cases/{case}'
            expected = case_identity(row, PROTOCOL.json())
            uniform = archived(f'{base}/uniform/result.json')
            if uniform['case'] != row['task_key']:
                raise ValueError(f'Wrong Uniform case: {case}')
            for arm in arms:
                result = archived(f'{base}/{arm}/result.json')
                if (result['case'], result['arm'], result['cap']) != (row['task_key'], arm, CAP):
                    raise ValueError(f'Wrong result for {case}/{arm}')
                candidates = result['candidates']

                def history_for(design):
                    return archived(f'{base}/paths/{design}/checkpoint.json')['history']

                old, _ = shortlist_winner(candidates, source_step, history_for)
                if (old['index'] if old else None) != result['winner']:
                    raise ValueError(f'Cannot reproduce archived selection: {case}/{arm}')
                winner, _ = shortlist_winner(candidates, args.selection_step, history_for)
                runs.append((case, arm, result, winner, uniform))
                if winner is None or winner['index'] == result['winner']:
                    continue
                design = winner['design']
                key = case, design
                if key in finals or key in new_paths:
                    continue
                if not re.fullmatch(r'[a-f0-9]{64}', design):
                    raise ValueError('Invalid winner design fingerprint')
                folder = f'{base}/paths/{design}'
                file = f'final_{CAP}.json'
                if archived(folder+'/task_identity.json') != expected:
                    raise ValueError(f'Changed physical path identity: {case}/{design}')
                if root+folder+'/'+file in names:
                    finals[key] = archived(folder+'/'+file)
                    continue
                target_case = out/'cases'/case
                cached = args.path_cache/'cases'/case/'paths'/design if args.path_cache else None
                if cached and (cached/file).is_file():
                    if read(cached/'task_identity.json') != expected:
                        raise ValueError(f'Changed cached path identity: {case}/{design}')
                    with np.load(cached/'design.npz', allow_pickle=False) as data:
                        if digest(data['x'].tolist()) != design:
                            raise ValueError(f'Changed cached density fingerprint: {case}/{design}')
                    if hashlib.sha256(archive.read(root+folder+'/design.npz')).hexdigest() != sha(cached/'design.npz'):
                        raise ValueError(f'Cached density file differs from archive: {case}/{design}')
                    finals[key] = read(cached/file)
                    continue
                dest = target_case/'paths'/design
                dest.mkdir(parents=True, exist_ok=True)
                for name in members[root+folder]:
                    target = dest/name.rsplit('/', 1)[-1]
                    if not target.exists():
                        target.write_bytes(archive.read(name))
                new_paths[key] = (row, out/'physical', target_case, design, CAP)

    if new_paths:
        materialize([rows[case] for case in sorted({key[0] for key in new_paths})],
                    ROOT/'data'/'physical.zip', out/'physical')
        with ProcessPoolExecutor(max_workers=args.cpu_workers, mp_context=get_context('spawn')) as pool:
            jobs = {key: pool.submit(path, *data) for key, data in new_paths.items()}
            for key, future in jobs.items():
                finals[key] = future.result()
    print(f'{len(finals)-len(new_paths)} reused alternate endings, {len(new_paths)} local continuations.',
          flush=True)

    base_name = lambda arm: f'{arm}_c{source_step}'
    trial_name = lambda arm: f'{arm}_reselect_c{args.selection_step}'
    output, changes, uniforms = [], {}, {}
    for case, arm, old, winner, uniform in runs:
        uniforms[case] = uniform
        output.append(dict(old, arm=base_name(arm)))
        index = winner['index'] if winner else None
        losing, _ = shortlist_losing_fe(old['candidates'], winner)
        if index == old['winner']:
            outcome = old
        elif winner:
            outcome = measured(finals[case, winner['design']], old['reference_eqfe'], losing)
        else:
            outcome = missing(old['reference_eqfe'], 'No valid 30-step candidate', losing)
        output.append({**old, **outcome, 'arm': trial_name(arm), 'winner': index,
                       'selection_step': args.selection_step})
        changes.setdefault(arm, []).append(dict(case=case, old_winner=old['winner'],
                                               winner=index, different=index != old['winner']))
    output.extend(uniforms.values())
    dump(out/'WINNERS.json', changes)
    report(out, output, (*[name for arm in arms for name in (base_name(arm), trial_name(arm))], 'uniform'),
           'selection replay (30-step feedback)', identity, config['min_coverage'],
           comparisons=[pair for arm in arms for pair in
                        ((trial_name(arm), base_name(arm)), (trial_name(arm), 'uniform'),
                         (base_name(arm), 'uniform'))])
    print(out/'REPORT.md', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--selection-step', type=int, choices=range(PREFIX+1), required=True)
    parser.add_argument('--arm', action='append', help='Archived Valid100 arm, can be repeated')
    parser.add_argument('--path-cache', type=Path, help='Optional exact-density path cache from a prior replay')
    parser.add_argument('--cpu-workers', type=int, default=worker_default())
    args = parser.parse_args()
    if args.cpu_workers < 1:
        parser.error('--cpu-workers must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'RUN.lock').open('a+') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        selection_run(args)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise SystemExit(f'ERROR: {exc}') from exc
