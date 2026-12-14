"""Run the PG1 and COARSE80 initializers on the original ID, OOD and CR splits."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from itertools import zip_longest
from math import isfinite
import multiprocessing
import os
from pathlib import Path
from statistics import mean
import sys
from zipfile import ZipFile

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))

from run_cr300 import configure_worker, CrossResolutionSIMP, default_workers
from run_id300 import CAP, KEYS, dump, read, rows, sha, workers_available
from initskill.methods.report07_complete_v1 import engine
from initskill.methods.report07_complete_v1.actions import fixed
from initskill.methods.trajectory_corpus50_v1.solver import SIMP
from locking import LOCK_EX, LOCK_NB, atomic_replace, flock
from numerics import NUMERICAL_ERRORS, PROTOCOL, path
from run_fixed_controls import save_design

DATA = PACKAGE / 'data'
BUNDLE = DATA / 'fixed_refs'
SPLITS = {'id': ('ID300', 64), 'ood': ('OOD300', 64), 'cr': ('CR300', 256)}
METHODS = {'pg1': 'PG1', 'coarse80': 'COARSE80_MPC'}
LABELS = {'pg1': 'PG1', 'coarse80': 'COARSE80'}


def load_inputs():
    meta = read(BUNDLE / 'MANIFEST.json')
    expected = {f'{key}{suffix}' for key in ('id', 'ood') for suffix in ('.zip', '.jsonl', '_uniform.json')}
    if set(meta['sha256']) != expected | {'history_endpoints.json'}:
        raise ValueError('Unexpected fixed-reference bundle contents')
    for name, digest in meta['sha256'].items():
        if sha(BUNDLE / name) != digest:
            raise ValueError(f'Fixed-reference bundle digest mismatch: {name}')
    cr_meta = read(DATA / 'MANIFEST.json')
    for name in ('data/test_cr300.jsonl', 'data/cr300.zip'):
        if sha(PACKAGE / name) != cr_meta['sha256'][name]:
            raise ValueError(f'CR physical bundle digest mismatch: {name}')

    manifests, archives, uniforms = {}, {}, {}
    for split, (_, grid) in SPLITS.items():
        manifest = DATA / 'test_cr300.jsonl' if split == 'cr' else BUNDLE / f'{split}.jsonl'
        archives[split] = DATA / 'cr300.zip' if split == 'cr' else BUNDLE / f'{split}.zip'
        tasks = rows(manifest)
        files = {}
        for row in tasks:
            case = row['source_task_id']
            if (not case.startswith('problem_') or not case[8:].isdecimal()
                    or row['task_key'] != f'test_{split}/{case}' or (row['nx'], row['ny']) != (grid, grid)
                    or set(row['assets']) != set(KEYS)):
                raise ValueError(f'Invalid physical case: {row["task_key"]}')
            for kind, asset in row['assets'].items():
                member = f'raw/test_{split}/{case}_{kind}.npy'
                if member in files or asset['path'] != member:
                    raise ValueError(f'Invalid or duplicated archive member: {member}')
                files[member] = asset['sha256']
        if len(tasks) != 300 or len({r['group_id'] for r in tasks}) != 300 or len(files) != 900:
            raise ValueError(f'Expected the original 300 distinct cases in {split}')
        manifests[split] = tasks, files
        if split != 'cr':
            baseline = read(BUNDLE / f'{split}_uniform.json')
            if set(baseline) != {r['task_key'] for r in tasks}:
                raise ValueError(f'Uniform coverage differs in {split}')
            uniforms[split] = baseline
    snapshots = read(BUNDLE / 'history_endpoints.json')
    cohorts = {key:{r['task_key'] for r in manifests[key][0]} for key in ('id', 'ood')}
    identities = {(r['split'],r['case'],r['method']) for r in snapshots}
    if len(identities) != len(snapshots) or any(
        key not in cohorts or case not in cohorts[key] or method not in METHODS
        for key, case, method in identities
    ):
        raise ValueError('Invalid or duplicated historical endpoint')
    return manifests, archives, uniforms, snapshots


def unpack(data, archive, files):
    with ZipFile(archive) as source:
        if len(source.namelist()) != len(files) or set(source.namelist()) != set(files):
            raise ValueError(f'Unexpected physical archive contents: {archive.name}')
        for member, expected in files.items():
            file = data / member
            if file.is_file() and sha(file) == expected:
                continue
            file.parent.mkdir(parents=True, exist_ok=True)
            tmp = file.with_suffix('.part')
            tmp.write_bytes(source.read(member))
            if sha(tmp) != expected:
                raise ValueError(f'Reference asset digest mismatch: {member}')
            atomic_replace(tmp, file)


def result_file(out, split, row, method):
    return out / 'cases' / split / row['source_task_id'] / method / 'result.json'


def run_one(out, data, split, row, method, cap):
    # The two 64² cohorts retain the earlier C04 solver. CR shares the
    # robust fine-grid solver and filter cache of the published CR300 experiment.
    engine.SIMP = CrossResolutionSIMP if split == 'cr' else SIMP
    target = result_file(out, split, row, method)
    if target.is_file():
        return
    case = target.parent
    ledger = None
    try:
        model, physics, ledger, _ = engine.context(row, case / 'init', PROTOCOL, dataset_root=data)
        model.cost_kind = 'source_reference'
        initial, _ = fixed(model, physics, METHODS[method])
        design = save_design(case, model, initial)
    except NUMERICAL_ERRORS as error:
        counts = ledger.summary()['FE_by_kind'] if ledger else {}
        dump(target, dict(case=row['task_key'], method=method, status='initialization_failed',
                          coarse_FE=counts.get('coarse_initialization', 0), error=str(error)))
        return
    coarse_fe = ledger.summary()['FE_by_kind'].get('coarse_initialization', 0)
    del model
    solved = path(row, data, case, design, cap)
    dump(target, dict(case=row['task_key'], method=method, status=solved['status'],
                      stop_step=solved['stop_step'], C_cap=solved['C500'], fine_FE=solved['total_FE'],
                      coarse_FE=coarse_fe, selected_path=design, error=solved['error']))


def load_cr_uniform(directory, tasks, solver):
    if directory is None:
        return {}
    config = read(directory / 'CONFIG.json')
    if (config.get('cap') != CAP or config.get('fixture') is not False or config.get('solver') != solver
            or config.get('bundle') != sha(DATA / 'MANIFEST.json')):
        raise ValueError('CR Uniform must be from the matching formal CR300 run and solver')
    uniform = {}
    for row in tasks:
        case = directory / 'cases' / row['source_task_id']
        file = case / 'uniform' / 'result.json'
        if not file.is_file():
            continue
        value = read(file)
        identity = read(case / 'uniform' / 'task_identity.json')
        if (value['case'] != row['task_key'] or identity['task_key'] != row['task_key']
                or identity['assets'] != {k:row['assets'][k]['sha256'] for k in KEYS}):
            raise ValueError(f'CR Uniform case mismatch: {row["task_key"]}')
        uniform[row['task_key']] = value
    return uniform


def tcap(record, cap):
    return record['stop_step'] if record['status'] == 'converged' else cap


def gain(left, right):
    a, b = left.get('C_cap'), right.get('C_cap')
    if all(isinstance(v, (int, float)) and isfinite(v) and v > 0 for v in (a, b)):
        return 100 * (1 - a / b)
    return None


def report(out, selected, uniforms, cap, smoke):
    detail, summary = [], {}
    lines = ['# PG1 与 COARSE80 测试集对比', '',
             ('离线检查使用 2 步细网格上限。' if smoke else
              '各题计入封顶步数。未真收敛或初态构造失败计 500 步。'),
             '柔度改善为正表示柔度更低，柔度括号为有效配对数。', '',
             '| 数据集 | 方法 | 平均封顶步数 | ΔT500 | 500 OC 内真收敛 | 500 OC 柔度改善 | 已结算 | 无有效终点 | 复用 |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for split, tasks in selected.items():
        n = len(tasks)
        uniform = uniforms.get(split, {})
        summary[split] = {}
        for method in METHODS:
            group = []
            for row in tasks:
                file = result_file(out, split, row, method)
                if not file.is_file():
                    continue
                value = read(file)
                key = row['task_key']
                if value['case'] != key or value['method'] != method:
                    raise ValueError(f'Unexpected result identity: {file}')
                u = uniform.get(key)
                t = tcap(value, cap)
                group.append(dict(split=split, method=method, case=key, T500=t,
                                  delta_T500=t-tcap(u, cap) if u is not None else None,
                                  status=value['status'], C=value.get('C_cap'),
                                  compliance_gain_pct=gain(value, u) if u is not None else None,
                                  coarse_FE=value.get('coarse_FE'), fine_FE=value.get('fine_FE'),
                                  source=value.get('source', 'this run'), error=value.get('error')))
            detail.extend(group)
            completed = len(group) == n
            paired = completed and all(r['delta_T500'] is not None for r in group)
            gains = [r['compliance_gain_pct'] for r in group if r['compliance_gain_pct'] is not None]
            stats = dict(planned=n, complete=len(group),
                         converged=sum(r['status']=='converged' for r in group),
                         failures=sum(r['status'] not in ('converged', 'censored') for r in group),
                         archived=sum(r['source'] != 'this run' for r in group),
                         mean_steps=mean(r['T500'] for r in group) if completed else None,
                         delta_T500=mean(r['delta_T500'] for r in group) if paired else None,
                         compliance_pairs=len(gains),
                         mean_compliance_gain_pct=mean(gains) if paired and gains else None)
            summary[split][method] = stats
            name = LABELS[method]
            conv = stats['converged']
            status = f'{len(group)}/{n} | {stats["failures"]} | {stats["archived"]}'
            if completed:
                delta = f'{stats["delta_T500"]:+.2f}' if paired else '—'
                g = f'{mean(gains):+.3f}%（{len(gains)} 对）' if paired and gains else '—'
                lines.append(f'| {SPLITS[split][0]} | {name} | {stats["mean_steps"]:.2f} | {delta} | '
                             f'{conv}（{conv/n:.1%}） | {g} | {status} |')
            else:
                lines.append(f'| {SPLITS[split][0]} | {name} | — | — | — | — | {status} |')
    if 'cr' in selected and len(uniforms.get('cr', {})) < len(selected['cr']) and not smoke:
        lines += ['', 'CR300 的 ΔT500 和柔度改善待接入同一协议下完整的 Uniform 结果。']
    dump(out / 'SUMMARY.json', dict(cap=cap, fixture=smoke, results=summary))
    temp = out / 'fixed_refs.tmp'
    with temp.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(detail[0]) if detail else ['case', 'method'])
        writer.writeheader()
        writer.writerows(detail)
    atomic_replace(temp, out / 'fixed_refs_results.csv')
    temp = out / 'FIXED_REFS_COMPARISON.tmp'
    temp.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    atomic_replace(temp, out / 'FIXED_REFS_COMPARISON.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('verify', 'smoke', 'run', 'report'))
    parser.add_argument('--datasets', nargs='+', choices=SPLITS, default=tuple(SPLITS))
    parser.add_argument('--method', choices=('both', *METHODS), default='both')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--limit', choices=range(1,301), type=int, metavar='N')
    parser.add_argument('--cr-solver', choices=('cholmod', 'superlu'), default='cholmod')
    parser.add_argument('--cr-uniform-from', type=Path)
    parser.add_argument('--fresh', action='store_true', help='Rerun eligible historical results instead of reusing them')
    args = parser.parse_args()
    workers = args.workers if args.workers is not None else (
        default_workers() if 'cr' in args.datasets else workers_available())
    if workers < 1 or (os.name == 'nt' and workers > 61):
        parser.error('Invalid worker count; Windows supports at most 61')
    all_tasks, archives, uniforms, snapshots = load_inputs()
    if args.command == 'verify':
        print('Verified ID300, OOD300 and CR300, plus the paired ID/OOD Uniform results.')
        return
    smoke = args.command == 'smoke'
    cap = 2 if smoke else CAP
    if smoke:
        uniforms = {}
    out = (args.out or PACKAGE / 'runs' / ('fixed_refs_smoke' if smoke else 'fixed_refs')).resolve()
    data = out / 'd'
    out.mkdir(parents=True, exist_ok=True)
    schedule = {split:all_tasks[split][0][:args.limit or (1 if smoke else 300)]
                for split in dict.fromkeys(args.datasets)}
    if 'cr' in schedule and not smoke:
        uniforms['cr'] = load_cr_uniform(args.cr_uniform_from, schedule['cr'], args.cr_solver)
    sources = [Path(__file__), *PACKAGE.glob('*.py'), *(PACKAGE / 'src').rglob('*.py')]
    identity = dict(data=sha(BUNDLE / 'MANIFEST.json'), cr_data=sha(DATA / 'MANIFEST.json'),
                    cr_solver=args.cr_solver, cap=cap, fixture=smoke, reuse=not args.fresh and not smoke,
                    sources={f.relative_to(PACKAGE).as_posix():sha(f) for f in sources})
    with (out / 'RUN.lock').open('a+') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        config = out / 'FIXED_REFS_CONFIG.json'
        if config.is_file() and read(config) != identity:
            parser.error('Run identity changed. Use a new output directory.')
        if args.command == 'report':
            if not config.is_file():
                parser.error('No formal fixed-reference run in --out')
            report(out, schedule, uniforms, cap, smoke)
            return
        if 'cr' in schedule and args.cr_solver == 'cholmod':
            import cvxopt.cholmod
        dump(config, identity)
        for split in schedule:
            unpack(data, archives[split], all_tasks[split][1])
        methods = tuple(METHODS) if args.method == 'both' else (args.method,)
        if identity['reuse']:
            lookup = {row['task_key']:row for tasks in schedule.values() for row in tasks}
            for item in snapshots:
                if item['case'] not in lookup or item['method'] not in methods:
                    continue
                file = result_file(out, item['split'], lookup[item['case']], item['method'])
                if not file.is_file():
                    dump(file, item)
        # Interleave splits so a single worker pool can advance each experiment.
        groups = [[(split,row) for row in markers] for split,markers in schedule.items()]
        interleaved = (entry for bucket in zip_longest(*groups) for entry in bucket if entry is not None)
        jobs = [(split,row,method) for split,row in interleaved for method in methods
                if not result_file(out, split, row, method).is_file()]
        print(f'{len(jobs)} pending runs, workers={workers}, datasets={list(schedule)}', flush=True)
        if jobs:
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=multiprocessing.get_context('spawn'),
                                     initializer=configure_worker, initargs=(data, out, args.cr_solver)) as pool:
                pending = {pool.submit(run_one,out,data,split,row,method,cap):(row['task_key'],method)
                           for split,row,method in jobs}
                for done,future in enumerate(as_completed(pending),1):
                    try:
                        future.result()
                    except Exception as error:
                        raise RuntimeError(f'Run failed: {pending[future]}') from error
                    if done % 25 == 0 or done == len(pending):
                        report(out,schedule,uniforms,cap,smoke)
                        print(f'{done}/{len(pending)} new runs recorded',flush=True)
        report(out,schedule,uniforms,cap,smoke)
    print(out / 'FIXED_REFS_COMPARISON.md',flush=True)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
