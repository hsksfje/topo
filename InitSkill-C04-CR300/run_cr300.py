"""Run the 256×256 CR300 experiment with frozen benchmarks and C04 Skills."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
from functools import partial
from math import isfinite
import multiprocessing
import os
from pathlib import Path
from shutil import copyfile
from statistics import mean
from threading import Semaphore
from zipfile import ZipFile

from run_id300 import (
    Ark, CAP, KEYS, MODEL, ROOT, DryProposals, compare_arms, dump, read, rows, sha,
    workers_available,
)
import numpy as np
from scipy import sparse

from fusion import C30
from initskill.methods.benchmark_init_v1 import common as benchmark
from initskill.methods.benchmark_init_v1.filter_cache import cached_filter
from initskill.methods.report07_complete_v1 import engine
from initskill.methods.report07_complete_v1.actions import fixed
from initskill.physics import SIMP
from locking import LOCK_EX, LOCK_NB, atomic_replace, flock
from numerics import NUMERICAL_ERRORS, PROTOCOL, path, prepare
from run_fixed_controls import evaluate_case, save_design
from skill_experiment import load_skill

METHODS = {'uniform': 'Uniform', 'ulu': 'Ulu PCA＋NN', 'wang': 'Wang PCA＋NN',
           'cnn': 'Yu CNN', 'meta': 'Meta-neural', 'early': 'Early Trajectories',
           'coarse30': 'COARSE30', 'equal_mean': '等权融合',
           'llm_fe': 'LLM＋FE', 'c04_196': 'C04 · 原始 Skill',
           'c04_193': 'C04 · 分组统计＋代表例', 'c04_194': 'C04 · 第 1 次独立复跑'}
NATIVE = ('meta', 'early')
LEARNED = ('ulu', 'wang', 'cnn', *NATIVE)
NUMERIC = tuple(METHODS)[:8]
ONLINE = tuple(METHODS)[8:]
DATA = ROOT / 'data'
WEIGHTS = DATA / 'weights'
FILTER_CACHE = None
CPU_SOLVER = "cholmod"


class CholeskyFactor:
    def __init__(self, factor):
        self.factor = factor

    def solve(self, rhs):
        from cvxopt import cholmod, matrix
        value = matrix(rhs)
        cholmod.solve(self.factor, value)
        return np.asarray(value).ravel()


class CrossResolutionSIMP(benchmark.BenchmarkSIMP):
    """Use one read-only CR CSR filter and the established robust benchmark FE."""
    def __init__(self, folder, config):
        SIMP.__init__(self, folder, config,
                      filter_factory=lambda centers, radius: cached_filter(FILTER_CACHE, centers, radius))

    def cpu_factor(self, system):
        if CPU_SOLVER == 'superlu':
            return super().cpu_factor(system)
        from cvxopt import cholmod, spmatrix

        pattern = sparse.tril(system, format='csc')
        indices = (pattern.indptr, pattern.indices)
        lower = pattern.tocoo(copy=False)
        matrix = spmatrix(lower.data, lower.row.astype(np.int64), lower.col.astype(np.int64),
                          size=lower.shape)
        previous = getattr(self, '_cholesky_pattern', None)
        try:
            if previous is None or any(not np.array_equal(a, b) for a, b in zip(indices, previous)):
                self._cholesky_symbolic = cholmod.symbolic(matrix, uplo='L')
                self._cholesky_pattern = tuple(a.copy() for a in indices)
            cholmod.numeric(matrix, self._cholesky_symbolic)
            return CholeskyFactor(self._cholesky_symbolic), 'cholmod-float64'
        except ArithmeticError:
            self._cholesky_pattern = None
            return super().cpu_factor(system)

    def update(self, x, ev):
        c = self.config
        dc = np.minimum(ev['gradient'], 0.)
        low, high, feasible = 0., 1e9, None
        lower, upper = np.maximum(c.xmin, x - c.move), np.minimum(1., x + c.move)
        for _ in range(250):
            mid = .5 * (low + high)
            new = np.clip(x * np.sqrt(-dc / self.dv / mid), lower, upper)
            # dv = H.T @ (1 / Hs); this is the mean of the filtered density.
            if float(self.dv @ new) / new.size > self.target:
                low = mid
            else:
                high, feasible = mid, new
            if (high - low) / (high + low) <= 1e-8 and feasible is not None:
                return feasible
        raise RuntimeError('Feasible-side OC bisection failed')


def configure_worker(data, out, solver="cholmod"):
    global FILTER_CACHE, CPU_SOLVER
    CPU_SOLVER = solver
    FILTER_CACHE = out / 'filter'
    benchmark.DATA = data
    os.environ['INITSKILL_FE_SOLVER'] = 'superlu'
    os.environ['INITSKILL_INCLUDE_CR'] = '1'
    os.environ['JAX_PLATFORMS'] = 'cpu'
    engine.SIMP = CrossResolutionSIMP


def verify_bundle():
    manifest = read(DATA / 'MANIFEST.json')
    for name, expected in manifest['sha256'].items():
        file = ROOT / name
        if not file.is_relative_to(DATA) or not file.is_file() or sha(file) != expected:
            raise ValueError(f'Bundle digest mismatch: {name}')
    tasks = rows(DATA / 'test_cr300.jsonl')
    if len(tasks) != 300 or len({r['group_id'] for r in tasks}) != 300:
        raise ValueError('Expected 300 distinct, original CR groups')
    files = {}
    for row in tasks:
        case = row['source_task_id']
        if (row['task_key'] != f'test_cr/{case}' or (row['nx'], row['ny']) != (256, 256)
                or row['force_on_fixed_dofs'] != 0 or not case.startswith('problem_')
                or not case[8:].isdecimal() or set(row['assets']) != set(KEYS)):
            raise ValueError('Invalid CR task or physical inputs')
        for name, info in row['assets'].items():
            member = f'raw/test_cr/{case}_{name}.npy'
            if info['path'] != member or member in files:
                raise ValueError('Invalid CR physical archive member')
            files[member] = info['sha256']
    skill_dir = DATA / 'skills'
    original = load_skill(skill_dir / 'Skill.json')
    if sha(skill_dir / 'Skill.json') != read(skill_dir / 'FROZEN.json')['skill_sha256']:
        raise ValueError('Original C04 Skill digest mismatch')
    examples = read(skill_dir / 'Skill_examples.json')
    if (examples['guidance'] != original['guidance'] or len(examples['rules']) != 3
            or any(len(r['evidence']) != 1 or not r['advice'] for r in examples['rules'])):
        raise ValueError('Invalid archived examples Skill')
    skills = {'c04_196': original, 'c04_193': examples,
              'c04_194': load_skill(skill_dir / 'Skill_repeat1.json')}
    return manifest, tasks, files, skills


def unpack(data, files):
    with ZipFile(DATA / 'cr300.zip') as archive:
        members = archive.namelist()
        if len(members) != len(files) or set(members) != set(files):
            raise ValueError('CR physical archive contents mismatch')
        for member, expected in files.items():
            file = data / member
            if file.is_file() and sha(file) == expected:
                continue
            file.parent.mkdir(parents=True, exist_ok=True)
            tmp = file.with_suffix('.part')
            tmp.write_bytes(archive.read(member))
            if sha(tmp) != expected:
                raise ValueError(f'Physical digest mismatch: {member}')
            atomic_replace(tmp, file)


def stage_native_weights(out, manifest):
    for method in NATIVE:
        relative = Path(manifest['models'][method]['folder']).relative_to('data/weights')
        for name in ('learned.eqx', 'config.json', 'frozen.json'):
            source, target = WEIGHTS / relative / name, out / relative / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.is_file():
                copyfile(source, target)
            if sha(source) != sha(target):
                raise ValueError(f'Native model staging digest mismatch: {target}')


def native_folder(out, row, method):
    return out / 'native' / 'native_predictions' / method / row['task_key']


def native_export(out, row, methods):
    from initskill.methods.benchmark_init_v1.meta_neural.export import export_one
    for method in methods:
        failure = native_folder(out, row, method) / 'failure.json'
        if not failure.is_file():
            try:
                export_one(out / 'native', method, row)
            except NUMERICAL_ERRORS as error:
                dump(failure, dict(case=row['task_key'], error=str(error)))


def predict_initial(out, method, row, model, physics=None):
    if method == 'uniform':
        return model.initial(), {}
    if method == 'coarse30':
        return fixed(model, physics, C30)
    if method in NATIVE:
        from initskill.methods.benchmark_init_v1.meta_neural.adapter import predict
        raw, meta = predict(out / 'native', row, method)
    elif method == 'cnn':
        from initskill.methods.benchmark_init_v1.cnn_encoder_decoder.core import predict_cnn
        raw, meta = predict_cnn(WEIGHTS, row)
    else:
        from initskill.methods.benchmark_init_v1.pca_python import predict
        raw, meta = predict(WEIGHTS, row, method)
    if raw.size == 64**2:
        import torch
        fields = torch.from_numpy(raw.reshape((64, 64), order='F'))[None, None]
        raw = torch.nn.functional.interpolate(
            fields, size=(model.ny, model.nx), mode='bilinear', align_corners=False
        )[0, 0].numpy().ravel(order='F')
    return benchmark.calibrate(raw, model), meta


def result_path(out, row, method, repeat):
    case = out / 'cases' / row['source_task_id']
    if method in ONLINE:
        return case / 'ab' / f'{method}_{repeat}' / 'feedback' / 'result.json'
    return case / method / 'result.json'


def run_numeric(row, data, out, method, cap):
    case = out / 'cases' / row['source_task_id']
    target = result_path(out, row, method, 1)
    if target.is_file():
        return
    if method in NATIVE:
        failure = native_folder(out, row, method) / 'failure.json'
        if failure.is_file():
            dump(target, dict(case=row['task_key'], status='native_prediction_failed',
                              error=read(failure)['error']))
            return
    reference = None
    if method == 'coarse30':
        try:
            reference = prepare(row, data, case)
        except NUMERICAL_ERRORS:
            # A coarse-only result is still meaningful if another reference failed.
            pass
    try:
        model, physics, ledger, _ = engine.context(row, case / method, PROTOCOL, dataset_root=data)
        if reference is None:
            model.cost_kind = 'source_reference'
            field, metadata = predict_initial(out, method, row, model, physics)
            initialization_fe = ledger.summary()['total_FE'] + metadata.get('initialization_FE', 0)
        else:
            artifact = case / 'references' / 'fields.npz'
            if sha(artifact) != reference['sha256']:
                raise ValueError('Shared reference fields changed')
            available = reference['methods'][C30]
            if available['error']:
                raise ValueError(available['error'])
            with np.load(artifact, allow_pickle=False) as fields:
                field = fields[C30]
            initialization_fe = sum(available['events'].values())
        design = save_design(case, model, field)
    except NUMERICAL_ERRORS as error:
        dump(target, dict(case=row['task_key'], status='initialization_failed', error=str(error)))
        return
    del model
    solved = path(row, data, case, design, cap)
    dump(target, dict(case=row['task_key'], status=solved['status'], stop_step=solved['stop_step'],
                      C_cap=solved['C500'], selected_path=design, error=solved['error'],
                      reference_FE=initialization_fe, winner_FE=solved['total_FE']))


def run_case(row, *, data, out, methods, repeat, cpu, api, slots, skills, cap):
    for method in methods:
        if method == 'equal_mean':
            evaluate_case(row, data, out, ('equal_mean',), cpu, cap)
        elif method in NUMERIC:
            cpu.submit(run_numeric, row, data, out, method, cap).result()
        else:
            compare_arms(row, data, out, ('feedback',), cpu, api, slots, cap,
                         skills.get(method), variant=f'{method}_{repeat}')


def steps(result, cap):
    return result['stop_step'] if result['status'] == 'converged' else cap


def paired_gain(left, right):
    a = left.get('C_cap')
    b = right.get('C_cap')
    if all(isinstance(v, (int, float)) and isfinite(v) and v > 0 for v in (a, b)):
        return 100 * (1 - a / b)
    return None


def write_report(out, tasks, cap, smoke):
    counts, details = {}, []
    uniform = {}
    for row in tasks:
        file = result_path(out, row, 'uniform', 1)
        if file.is_file():
            uniform[row['task_key']] = read(file)
    plans = [(m, 1) for m in NUMERIC] + [(m, i) for i in (1, 2, 3) for m in ONLINE]
    lines = [f'# CR300 跨分辨率对比 {"（离线试跑）" if smoke else ""}', '',
             f'256×256，同一批 {len(tasks)} 题。无有效终点或未真收敛的题按 {cap} 步计。'
             '柔度采用有效停止点，达到上限仍未收敛则取上限处柔度。正值表示柔度降低。', '',
             '| 方法 | 平均封顶步数 | ΔT500 | 500 OC 内真收敛 | 500 OC 柔度改善 |',
             '| --- | ---: | ---: | ---: | ---: |']
    for method, repeat in plans:
        group = []
        for row in tasks:
            key = row['task_key']
            file = result_path(out, row, method, repeat)
            if not file.is_file():
                continue
            record = read(file)
            if record['case'] != key:
                raise ValueError(f'Cross-resolution task mismatch: {file}')
            ref = uniform.get(key)
            group.append(dict(case=key, method=method, repeat=repeat, status=record['status'],
                              stop_step=record.get('stop_step'), capped_steps=steps(record, cap),
                              delta=steps(record, cap) - steps(ref, cap) if ref else None,
                              compliance=record.get('C_cap'), gain=paired_gain(record, ref) if ref else None,
                              winner=record.get('winner'), error=record.get('error')))
        details.extend(group)
        if not group and repeat != 1:
            continue
        name = METHODS[method] + (f' · 第 {repeat} 轮' if method in ONLINE else '')
        converged = sum(r['status'] == 'converged' for r in group)
        complete = len(group) == len(tasks)
        gains = [r['gain'] for r in group if r['gain'] is not None]
        paired = complete and len(uniform) == len(tasks)
        counts[name] = dict(planned=len(tasks), recorded=len(group), converged=converged,
                            failures=sum(r['status'] not in ('converged', 'censored') for r in group),
                            mean_capped_steps=mean(r['capped_steps'] for r in group) if complete else None,
                            delta_T500=mean(r['delta'] for r in group) if paired else None,
                            compliance_pairs=len(gains),
                            compliance_gain_pct=mean(gains) if paired and gains else None)
        delta = f"{counts[name]['delta_T500']:+.2f}" if paired else '—'
        gain = f'{mean(gains):+.3f}%（{len(gains)} 对）' if paired and gains else '—'
        if complete:
            lines.append(f"| {name} | {counts[name]['mean_capped_steps']:.2f} | {delta} | "
                         f"{converged}（{converged / len(tasks):.1%}） | {gain} |")
        else:
            lines.append(f'| {name} | — | — | — | — |')
    lines.extend(['', '| 方法 | 已记录 | 无有效终点 |', '| --- | ---: | ---: |'])
    lines.extend(f"| {name} | {val['recorded']}/{val['planned']} | {val['failures']} |"
                 for name, val in counts.items())
    dump(out / 'SUMMARY.json', dict(nx=256, ny=256, fixture=smoke, cap=cap, methods=counts))
    tmp = out / 'CR300_COMPARISON.tmp'
    tmp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    atomic_replace(tmp, out / 'CR300_COMPARISON.md')
    tmp = out / 'cr300_results.tmp'
    with tmp.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(details[0]) if details else ['case', 'method'])
        writer.writeheader()
        writer.writerows(details)
    atomic_replace(tmp, out / 'cr300_results.csv')


def default_workers():
    # A CR sparse factorization and the optional Decimal refinement use substantially
    # more memory per job than at 64². Retain headroom for the shared filter and OS.
    try:
        import psutil
        gib = 1024**3
        return max(1, min(workers_available(), int((psutil.virtual_memory().available - 2*gib) // (3*gib))))
    except ImportError:
        return min(4, workers_available())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('verify', 'export-native', 'smoke', 'run', 'report'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--methods', choices=('first', 'baselines', 'online', *METHODS), default='first')
    parser.add_argument('--repeat', choices=(1, 2, 3), type=int, default=1)
    parser.add_argument('--limit', choices=range(1, 301), type=int, metavar='N')
    parser.add_argument('--workers', type=int, default=default_workers())
    parser.add_argument('--solver', choices=('cholmod', 'superlu'), default='cholmod')
    parser.add_argument('--native-workers', type=int, default=1)
    parser.add_argument('--api-workers', type=int, default=24)
    parser.add_argument('--api-interval', type=float, default=1.0)
    parser.add_argument('--env-file', type=Path, default=ROOT / '.env.zj')
    parser.add_argument('--native-methods', nargs='+', choices=NATIVE, default=NATIVE)
    args = parser.parse_args()
    if (min(args.workers, args.native_workers, args.api_workers) < 1
            or not isfinite(args.api_interval) or args.api_interval < 0
            or (os.name == 'nt' and max(args.workers, args.native_workers) > 61)):
        parser.error('Invalid worker counts or API interval')
    manifest, all_tasks, files, skills = verify_bundle()
    if args.command == 'verify':
        print(f'Verified {len(all_tasks)} original CR300 tasks, 5 frozen models and 3 frozen Skills')
        return
    smoke = args.command == 'smoke'
    cap = 35 if smoke else CAP
    tasks = all_tasks[:args.limit or (1 if smoke else len(all_tasks))]
    out = (args.out or ROOT / 'runs' / ('cr_smoke' if smoke else 'cr300')).resolve()
    out.mkdir(parents=True, exist_ok=True)
    data = out / 'd'
    ctx = multiprocessing.get_context('spawn')
    with (out / 'RUN.lock').open('a+') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        if args.command == 'export-native':
            # Surface a missing native environment before writing any failure markers.
            from initskill.methods.benchmark_init_v1.meta_neural import core
            configure_worker(data, out)
            core.backend()
            unpack(data, files)
            stage_native_weights(out / 'native', manifest)
            workers = min(args.native_workers, len(tasks))
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                     initializer=configure_worker, initargs=(data, out)) as pool:
                work = [pool.submit(native_export, out, r, tuple(args.native_methods)) for r in tasks]
                for done, future in enumerate(as_completed(work), 1):
                    future.result()
                    if done % 10 == 0 or done == len(tasks):
                        print(f'Native designs {done}/{len(tasks)}', flush=True)
            return
        config = out / 'CONFIG.json'
        sources = [*ROOT.glob('*.py'), *(ROOT / 'src').rglob('*.py')]
        identity = dict(bundle=sha(DATA / 'MANIFEST.json'), cap=cap, fixture=smoke, model=MODEL, solver=args.solver,
                        code={f.relative_to(ROOT).as_posix(): sha(f) for f in sorted(sources)})
        if config.is_file() and read(config) != identity:
            parser.error('Run identity changed. Use an output directory for this code and protocol.')
        if args.command == 'report':
            if not config.is_file():
                parser.error('Existing formal run required.')
            write_report(out, tasks, cap, smoke)
            return
        default = ('uniform', 'coarse30', 'equal_mean', *ONLINE) if smoke else NUMERIC + ONLINE
        groups = {'first': default if args.repeat == 1 else ONLINE, 'baselines': NUMERIC, 'online': ONLINE}
        methods = groups.get(args.methods, (args.methods,))
        if args.repeat > 1 and any(m in NUMERIC for m in methods):
            parser.error('Repeat 2 and 3 are for online methods. Numeric baselines are shared.')
        if args.solver == 'cholmod':
            import cvxopt.cholmod
        if set(methods) & {'ulu', 'wang', 'cnn'}:
            import torch
        for method in set(methods) & set(NATIVE):
            missing = sum(not any((native_folder(out, row, method) / f).is_file()
                                  for f in ('metadata.json', 'failure.json')) for row in tasks)
            if missing:
                parser.error(f'{method}: {missing} missing native layouts. Run export-native with the same --out.')
        dump(config, identity)
        unpack(data, files)
        api_enabled = bool(set(methods) & set(ONLINE)) and not smoke
        api = DryProposals() if smoke else Ark(args.env_file, args.api_interval) if api_enabled else None
        print(f'{len(tasks)} CR cases, methods={methods}, repeat={args.repeat}, CPU={args.workers}, solver={args.solver}', flush=True)
        try:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx,
                                     initializer=configure_worker, initargs=(data, out, args.solver)) as cpu:
                task = partial(run_case, data=data, out=out, methods=methods, repeat=args.repeat, cpu=cpu,
                               api=api, slots=Semaphore(args.api_workers), skills=skills, cap=cap)
                threads = args.workers + (2 * args.api_workers if api_enabled else 0)
                with ThreadPoolExecutor(max_workers=min(len(tasks), threads)) as cases:
                    work = {cases.submit(task, row): row['task_key'] for row in tasks}
                    for done, future in enumerate(as_completed(work), 1):
                        try:
                            future.result()
                        except Exception as error:
                            raise RuntimeError(f'Failed on {work[future]}') from error
                        if done % 5 == 0 or done == len(tasks):
                            write_report(out, tasks, cap, smoke)
                            print(f'{done}/{len(tasks)} recorded', flush=True)
        finally:
            if api_enabled:
                api.close()
    print(out / 'CR300_COMPARISON.md', flush=True)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
