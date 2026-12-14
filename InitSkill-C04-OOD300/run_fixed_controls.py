"""Run the deterministic equal blend and fixed-reference screening on META64 ID300."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
from functools import partial
import multiprocessing
import os
from pathlib import Path
import time

# Sets single-threaded BLAS and the bundled source path before importing NumPy.
from run_id300 import ROOT, unpack, workers_available

import numpy as np

from fusion import physical_density
from initskill.methods.report07_complete_v1.actions import project
from initskill.methods.report07_complete_v1.common import MODEL, digest, dump, npz, read, sha
from initskill.methods.report07_complete_v1.engine import context
from locking import LOCK_EX, LOCK_NB, atomic_replace, flock
from numerics import CAP, COARSE_WEIGHT, NUMERICAL_ERRORS, PREFIX, PROTOCOL, path, prepare
from skill_experiment import describe, load_baseline, paired

ARMS = ('equal_mean', 'fixed_screen')
FIELDS = ('case', 'arm', 'status', 'cap', 'references', 'winner', 'valid_prefixes', 'distinct_layouts',
          'stop_step', 'C_cap', 'C_at_501', 'budget_converged', 'reference_fe',
          'reference_eqfe', 'losing_FE', 'winner_FE', 'total_eqfe', 'processing_work_seconds',
          'phase_wall_seconds_this_run', 'error')


def save_design(case, model, field):
    key = digest(field.tolist())
    target = case/'paths'/key/'design.npz'
    if not target.is_file():
        npz(target, x=field, density=physical_density(model, field))
    return key


def prepare_designs(row, data, case, arms):
    reference = prepare(row, data, case)
    artifact = case/'references'/'fields.npz'
    if sha(artifact) != reference['sha256']:
        raise ValueError('Reference fields changed')
    with np.load(artifact, allow_pickle=False) as archive:
        fields = {name: archive[name] for name in archive.files}
    model, _, _, _ = context(row, case/'references', PROTOCOL, dataset_root=data)
    fixed = {}
    if 'fixed_screen' in arms:
        fixed = {name: save_design(case, model, field) for name, field in fields.items()}
    equal, error = None, None
    if 'equal_mean' in arms:
        try:
            blended = project(model, np.mean(list(fields.values()), axis=0))
            equal = save_design(case, model, blended)
        except NUMERICAL_ERRORS as exc:
            error = str(exc)
    return reference, tuple(fields), fixed, equal, error


def evaluate_case(row, data, out, arms, cpu, cap):
    case = out/'cases'/row['source_task_id']
    active = [arm for arm in arms if not (case/arm/'result.json').is_file()]
    if not active:
        return
    try:
        reference, names, fixed, equal, equal_error = cpu.submit(prepare_designs, row, data, case, active).result()
    except NUMERICAL_ERRORS as exc:
        for arm in active:
            dump(case/arm/'result.json', dict(case=row['task_key'], arm=arm, cap=cap,
                 status='reference_failed', error=str(exc), budget_converged=False))
        return
    reference_fe = reference['total_FE']
    coarse = reference['FE_by_kind'].get('coarse_initialization', 0)
    ref_eq = reference_fe - (1 - COARSE_WEIGHT) * coarse
    ref_seconds = sum(note['seconds'] for note in reference['methods'].values())

    for arm in active:
        started = time.perf_counter()
        chosen, error, prefixes, losing = None, None, [], []
        if arm == 'equal_mean':
            chosen = ('equal_mean', equal) if equal is not None else None
            error = equal_error
        else:
            jobs = {key: cpu.submit(path, row, data, case, key, PREFIX)
                    for key in dict.fromkeys(fixed.values())}
            prefixes = [dict(method=name, design=key, **jobs[key].result()) for name, key in fixed.items()]
            usable = sorted((p for p in prefixes if p['status'] == 'valid'),
                            key=lambda p: (p['C30'], names.index(p['method'])))
            if usable:
                winner = usable[0]
                chosen = winner['method'], winner['design']
            losing = [job.result() for key, job in jobs.items() if chosen is None or key != chosen[1]]
        solved = cpu.submit(path, row, data, case, chosen[1], cap).result() if chosen else None
        losing_fe = sum(p['total_FE'] for p in losing)
        winning_fe = solved['total_FE'] if solved else 0
        eqfe = ref_eq + losing_fe + winning_fe
        history = solved['history'] if solved else []
        within = [v['compliance'] for v in history if v['fe'] + ref_eq + losing_fe <= 501]
        status = solved['status'] if solved else 'no_usable_candidate'
        result = dict(case=row['task_key'], arm=arm, status=status, cap=cap, references=names,
                      winner=chosen[0] if chosen else None, selected_path=chosen[1] if chosen else None,
                      prefixes=prefixes,
                      valid_prefixes=sum(v['status'] == 'valid' for v in prefixes),
                      distinct_layouts=len(set(fixed.values())) if arm == 'fixed_screen' else int(equal is not None),
                      stop_step=solved['stop_step'] if solved else None,
                      C_cap=solved['C500'] if solved else None,
                      C_at_501=within[-1] if within and status != 'failed' else None,
                      budget_converged=status == 'converged' and eqfe <= 501,
                      reference_fe=reference_fe, reference_eqfe=ref_eq,
                      losing_FE=losing_fe, winner_FE=winning_fe, total_eqfe=eqfe,
                      processing_work_seconds=ref_seconds+sum(p['seconds'] for p in losing)
                      + (solved['seconds'] if solved else 0.),
                      phase_wall_seconds_this_run=time.perf_counter()-started,
                      error=solved['error'] if solved else error)
        dump(case/arm/'result.json', result)


def report(out, tasks, historical):
    current = {arm: {} for arm in ARMS}
    for task in tasks:
        for arm in ARMS:
            file = out/'cases'/task['source_task_id']/arm/'result.json'
            if file.is_file():
                current[arm][task['task_key']] = read(file)
    rows = [row for arm in current.values() for row in arm.values()]
    stats = {arm: describe(list(values.values())) for arm, values in current.items()}
    exact = sorted(current['fixed_screen'].keys() & current['equal_mean'].keys())
    pairs = {'fixed_screen vs equal_mean': paired(current['fixed_screen'], current['equal_mean'], exact)}
    if historical is not None:
        for arm in ARMS:
            for old_arm in ('blind', 'feedback'):
                current_arm = current[arm]
                old = {key: r for (key, name), r in historical.items() if name == old_arm}
                pairs[f'{arm} vs historical {old_arm}'] = paired(current_arm, old, sorted(current_arm))
    dump(out/'SUMMARY.json', dict(in_scope=len(tasks), arms=stats, paired=pairs))
    temporary = out/'results.tmp'
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    atomic_replace(temporary, out/'results.csv')

    lines = ['# ID300 固定融合与三选一对照', '',
             '正向改善表示柔度更低。柔度均值仅使用双方均有效的同题结果。', '',
             '| 运行组 | 已结算 | 真收敛 | 等预算真收敛 | 失败 | 平均总等效 FE |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name, v in stats.items():
        fe = '—' if v['mean_total_eqfe'] is None else f"{v['mean_total_eqfe']:.2f}"
        lines.append(f"| {name} | {v['cases']} | {v['converged']} | {v['budget_converged']} | {v['failures']} | {fe} |")
    lines.extend(['', '| 同题配对 | 结算数 | C500 改善（有效题） | 等 501 FE 改善（有效题） | 等 FE 改善／退化超过 1% |',
                  '| --- | ---: | ---: | ---: | ---: |'])
    for name, v in pairs.items():
        quality = [f"{g['mean']:+.3f}%（{g['pairs']}）" if g['pairs'] else '—'
                   for g in (v['C_cap'], v['C_at_501'])]
        tail = v['C_at_501']
        lines.append(f"| {name} | {v['n']} | {quality[0]} | {quality[1]} | "
                     f"{tail['better_gt_1']} / {tail['worse_gt_1']} |")
    temporary = out/'FIXED_COMPARISON.tmp'
    temporary.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    atomic_replace(temporary, out/'FIXED_COMPARISON.md')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command', choices=('verify', 'smoke', 'run'))
    cli.add_argument('--arm', choices=(*ARMS, 'all'), default='all')
    cli.add_argument('--output', type=Path)
    cli.add_argument('--workers', type=int, default=workers_available())
    cli.add_argument('--limit', type=int)
    args = cli.parse_args()
    if args.workers < 1 or (os.name == 'nt' and args.workers > 61):
        cli.error('Invalid FE worker count')
    if args.limit is not None and not 1 <= args.limit <= 300:
        cli.error('Expected case limit from 1 to 300')
    smoke = args.command == 'smoke'
    out = (args.output or ROOT/('smoke_results_fixed' if smoke else 'results_fixed')).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out/'RUN.lock').open('a+') as lock:
        flock(lock, LOCK_EX|LOCK_NB)
        data = out/'dataset'
        tasks, provenance = unpack(data)
        old_protocol = dict(data=provenance, model=MODEL, reasoning='low', cap=CAP, prefix=PREFIX,
                            selector='minimum_valid_C30_then_index')
        _, historical = load_baseline(ROOT/'data'/'historical_no_skill.json', old_protocol, tasks)
        print(f'Verified {len(tasks)} ID300 cases and {len(historical)} historical rows', flush=True)
        if args.command == 'verify':
            return
        cap = 35 if smoke else CAP
        code = ('run_fixed_controls.py', 'run_id300.py', 'numerics.py', 'fusion.py', 'skill_experiment.py')
        identity = dict(data=provenance, cap=cap, prefix=PREFIX, arms=list(ARMS),
                        code={f: sha(ROOT/f) for f in code},
                        historical_sha256=sha(ROOT/'data'/'historical_no_skill.json'))
        config = out/'CONFIG.json'
        if config.is_file() and read(config) != identity:
            cli.error('Output identity changed. Use a new output directory.')
        dump(config, identity)
        selected = tasks[:args.limit or (3 if smoke else len(tasks))]
        arms = ARMS if args.arm == 'all' else (args.arm,)
        print(f'Running {len(selected)} cases, arms={arms}, FE workers={args.workers}', flush=True)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as cpu:
            run_case = partial(evaluate_case, data=data, out=out, arms=arms, cpu=cpu, cap=cap)
            with ThreadPoolExecutor(max_workers=min(len(selected), max(2, args.workers))) as coordinator:
                work = {coordinator.submit(run_case, row): row['task_key'] for row in selected}
                for done, future in enumerate(as_completed(work), 1):
                    future.result()
                    print(f'{done}/{len(selected)} {work[future]} recorded', flush=True)
                    if done % 5 == 0:
                        report(out, selected, None if smoke else historical)
        report(out, selected, None if smoke else historical)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
