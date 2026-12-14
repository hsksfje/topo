"""Run the four remaining OOD300 methods using the first frozen C04 Skill."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
from functools import partial
from math import isfinite
import multiprocessing
import os
from pathlib import Path
from statistics import mean
from threading import Semaphore
from zipfile import ZipFile

from run_id300 import (
    Ark, CAP, KEYS, MODEL, ROOT, DryProposals, compare_arms, dump, read, rows, sha,
    workers_available,
)
from fusion import C30
from initskill.methods.report07_complete_v1.actions import fixed
from initskill.methods.report07_complete_v1.engine import context
from locking import LOCK_EX, LOCK_NB, atomic_replace, flock
from numerics import NUMERICAL_ERRORS, PROTOCOL, path
from run_fixed_controls import evaluate_case, save_design
from skill_experiment import load_skill

BUNDLE = ROOT / 'data' / 'ood300'
SKILL_SHA256 = '6dce2c4687c7d0b86e015456707106fc65c25b6a5d0538e39136622f40a66364'
METHODS = {'coarse30': 'COARSE30', 'equal_mean': '等权融合',
           'llm_fe': 'LLM＋FE', 'c04': 'C04'}
DISPLAY = ('Uniform', 'Ulu PCA＋NN', 'Wang PCA＋NN', 'Yu CNN',
           'Meta-neural', 'Early Trajectories', *METHODS.values())
LLM_METHODS = ('llm_fe', 'c04')


def verify_bundle():
    meta = read(BUNDLE / 'MANIFEST.json')
    for name, expected in meta['sha256'].items():
        if Path(name).name != name or sha(BUNDLE / name) != expected:
            raise ValueError(f'Unexpected bundle digest: {name}')
    frozen = read(BUNDLE / 'FROZEN.json')
    if (sha(BUNDLE / 'Skill.json') != SKILL_SHA256 or frozen['skill_sha256'] != SKILL_SHA256
            or frozen['model'] != MODEL or frozen['reasoning'] != 'low'):
        raise ValueError('Expected the original frozen C04 Skill')
    manifest = rows(BUNDLE / 'test_ood300.jsonl')
    if len(manifest) != 300 or len({r['group_id'] for r in manifest}) != 300:
        raise ValueError('Expected 300 distinct original OOD groups')
    files = {}
    for row in manifest:
        case = row['source_task_id']
        if (not case.startswith('problem_') or not case[8:].isdecimal()
                or row['task_key'] != f'test_ood/{case}' or (row['nx'], row['ny']) != (64, 64)
                or set(row['assets']) != set(KEYS)):
            raise ValueError(f'Invalid OOD task: {case}')
        for kind, asset in row['assets'].items():
            member = f'raw/test_ood/{case}_{kind}.npy'
            if asset['path'] != member:
                raise ValueError(f'Invalid asset: {member}')
            files[member] = asset['sha256']
    if len(files) != 900:
        raise ValueError('Duplicate OOD case')
    baselines = read(BUNDLE / 'baselines.json')
    expected_keys = {r['task_key'] for r in manifest}
    if set(baselines) != set(DISPLAY[:6]) or any(
        set(values) != expected_keys or any(row['case'] != key for key, row in values.items())
        for values in baselines.values()
    ):
        raise ValueError('OOD benchmark coverage mismatch')
    return manifest, files, baselines, load_skill(BUNDLE / 'Skill.json')


def unpack_ood(target, files):
    with ZipFile(BUNDLE / 'physical.zip') as source:
        if len(source.namelist()) != len(files) or set(source.namelist()) != set(files):
            raise ValueError('Unexpected OOD physical archive contents')
        for member, digest in files.items():
            output = target / member
            if output.is_file() and sha(output) == digest:
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix('.part')
            temporary.write_bytes(source.read(member))
            if sha(temporary) != digest:
                raise ValueError(f'Physical digest mismatch: {member}')
            atomic_replace(temporary, output)


def result_path(case, method):
    if method in LLM_METHODS:
        return case / 'ab' / method / 'feedback' / 'result.json'
    return case / method / 'result.json'


def run_coarse(row, data, case, cap):
    target = result_path(case, 'coarse30')
    if target.is_file():
        return
    try:
        model, physics, ledger, _ = context(row, case / 'coarse30', PROTOCOL, dataset_root=data)
        model.cost_kind = 'source_reference'
        field = fixed(model, physics, C30)[0]
        design = save_design(case, model, field)
    except NUMERICAL_ERRORS as error:
        dump(target, dict(case=row['task_key'], status='reference_failed', error=str(error)))
        return
    solved = path(row, data, case, design, cap)
    dump(target, dict(case=row['task_key'], status=solved['status'], stop_step=solved['stop_step'],
                      C_cap=solved['C500'], selected_path=design, error=solved['error'],
                      reference_FE=ledger.summary().get('total_FE', 0),
                      winner_FE=solved['total_FE']))


def run_case(row, *, data, out, methods, cpu, api, slots, skill, cap):
    case = out / 'cases' / row['source_task_id']
    if 'coarse30' in methods:
        cpu.submit(run_coarse, row, data, case, cap).result()
    if 'equal_mean' in methods:
        evaluate_case(row, data, out, ('equal_mean',), cpu, cap)
    for method in LLM_METHODS:
        if method in methods:
            compare_arms(row, data, out, ('feedback',), cpu, api, slots, cap,
                         skill if method == 'c04' else None, variant=method)


def capped(row, cap):
    return row['stop_step'] if row['status'] == 'converged' else cap


def paired_gain(row, baseline):
    a, b = row.get('C_cap'), baseline.get('C_cap')
    if all(isinstance(c, (int, float)) and isfinite(c) and c > 0 for c in (a, b)):
        return 100 * (1 - a / b)
    return None


def write_report(out, tasks, baselines, cap, smoke):
    # Keep the comparator and measured cases paired, even when only a subset is requested.
    keys = {r['task_key'] for r in tasks}
    records = {name: {key: value for key, value in data.items() if key in keys}
               for name, data in baselines.items()} if not smoke else {}
    for method, name in METHODS.items():
        values = {}
        for row in tasks:
            file = result_path(out / 'cases' / row['source_task_id'], method)
            if file.is_file():
                result = read(file)
                if result['case'] != row['task_key']:
                    raise ValueError(f'Wrong case in {file}')
                values[result['case']] = result
        records[name] = values
    stats, details = {}, []
    n = len(tasks)
    for name in DISPLAY:
        if name not in records:
            continue
        results = records[name]
        values = []
        for key, row in sorted(results.items()):
            step = capped(row, cap)
            uniform = records['Uniform'][key] if not smoke else None
            diff = step - capped(uniform, cap) if not smoke else None
            gain = paired_gain(row, uniform) if not smoke else None
            values.append(dict(method=name, case=key, status=row['status'], stop_step=row.get('stop_step'),
                               T500=step, delta_T500=diff, C_cap=row.get('C_cap'),
                               compliance_gain_pct=gain, references=row.get('references'),
                               winner=row.get('winner'), error=row.get('error')))
        details.extend(values)
        gains = [r['compliance_gain_pct'] for r in values if r['compliance_gain_pct'] is not None]
        complete = len(values) == n
        stats[name] = dict(
            planned=n, recorded=len(values), complete=complete,
            mean_capped_steps=mean(r['T500'] for r in values) if complete else None,
            delta_T500=mean(r['delta_T500'] for r in values) if complete and not smoke else None,
            converged=sum(r['status'] == 'converged' for r in values),
            failures=sum(r['status'] not in ('converged', 'censored') for r in values),
            compliance_pairs=len(gains),
            mean_compliance_gain_pct=mean(gains) if gains and complete else None)
    dump(out / 'SUMMARY.json', dict(min_OC=60, cap=cap, fixture=smoke, methods=stats))
    temp = out / 'ood300_results.tmp'
    with temp.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(details[0]) if details else ['method', 'case'])
        writer.writeheader()
        writer.writerows(details)
    atomic_replace(temp, out / 'ood300_results.csv')

    common = '未真收敛或无有效终点的题，步数计 500。柔度使用有效停止点，达到上限仍未收敛的题取第 500 步。'
    lines = [f'# OOD300 {"离线冒烟试算" if smoke else "对比结果"}', '',
             f'本表计划 {n} 道。' + ('试算使用模拟配方与 35 步上限。' if smoke else
             '各方法至少运行 60 步，最多 500 步。' + common),
             '柔度改善为正表示柔度更低。括号内的配对数为有效柔度题数。', '',
             '| 方法 | 平均封顶步数 | ΔT500 | 500 OC 内真收敛 | 500 OC 柔度改善 |',
             '| --- | ---: | ---: | ---: | ---: |']
    for name, val in stats.items():
        if not val['complete']:
            lines.append(f'| {name} | — | — | — | — |')
            continue
        delta = '—' if val['delta_T500'] is None else f"{val['delta_T500']:+.2f}"
        g = val['mean_compliance_gain_pct']
        gain = '—' if g is None else f"{g:+.3f}%（{val['compliance_pairs']} 对）"
        conv = val['converged']
        lines.append(f"| {name} | {val['mean_capped_steps']:.2f} | {delta} | "
                     f"{conv}（{conv/n:.1%}） | {gain} |")
    lines += ['', '| 新跑方法 | 已记录 | 无有效终点 |', '| --- | ---: | ---: |']
    for name in METHODS.values():
        val = stats[name]
        lines.append(f"| {name} | {val['recorded']}/{n} | {val['failures']} |")
    tmp = out / 'OOD300_COMPARISON.tmp'
    tmp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    atomic_replace(tmp, out / 'OOD300_COMPARISON.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('verify', 'smoke', 'run', 'report'))
    parser.add_argument('--methods', choices=('all', 'fixed', *METHODS), default='all')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--env-file', type=Path, default=ROOT / '.env.zj')
    parser.add_argument('--workers', type=int, default=workers_available())
    parser.add_argument('--api-workers', type=int, default=24)
    parser.add_argument('--api-interval', type=float, default=1.0)
    parser.add_argument('--limit', type=int, choices=range(1, 301), metavar='N')
    args = parser.parse_args()
    if (min(args.workers, args.api_workers) < 1 or not isfinite(args.api_interval)
            or args.api_interval < 0 or (os.name == 'nt' and args.workers > 61)):
        parser.error('Invalid worker counts or API interval (Windows CPU maximum: 61)')
    tasks, files, baselines, skill = verify_bundle()
    if args.command == 'verify':
        print(f'Verified {len(tasks)} OOD300 cases and original Skill {SKILL_SHA256}')
        return
    smoke = args.command == 'smoke'
    cap = 35 if smoke else CAP
    target = (args.out or ROOT / 'runs' / ('ood_smoke' if smoke else 'ood300')).resolve()
    selected = tasks[:args.limit or (2 if smoke else len(tasks))]
    methods = tuple(METHODS) if args.methods == 'all' else (
        ('coarse30', 'equal_mean') if args.methods == 'fixed' else (args.methods,))
    target.mkdir(parents=True, exist_ok=True)
    with (target / 'RUN.lock').open('a+') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        config = target / 'CONFIG.json'
        source = sorted([*ROOT.glob('*.py'), *(ROOT / 'src').rglob('*.py')])
        identity = dict(seed=sha(BUNDLE / 'MANIFEST.json'), cap=cap, fixture=smoke,
                        source={file.relative_to(ROOT).as_posix(): sha(file) for file in source})
        if config.is_file() and read(config) != identity:
            parser.error('Output identity changed. Use a new --out.')
        if args.command == 'report':
            if not config.is_file():
                parser.error('No run in --out')
            write_report(target, selected, baselines, cap, smoke)
            return
        dump(config, identity)
        data = target / 'd'
        unpack_ood(data, files)
        needs_api = any(m in LLM_METHODS for m in methods)
        api = DryProposals() if smoke else Ark(args.env_file, args.api_interval) if needs_api else None
        print(f'{len(selected)} cases, {methods}, CPU workers={args.workers}, '
              f'API workers={args.api_workers if needs_api and not smoke else 0}', flush=True)
        try:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as cpu:
                run = partial(run_case, data=data, out=target, methods=methods, cpu=cpu, api=api,
                              slots=Semaphore(args.api_workers), skill=skill, cap=cap)
                threads = args.workers + (2 * args.api_workers if needs_api else 0)
                with ThreadPoolExecutor(max_workers=min(len(selected), threads)) as pool:
                    pending = {pool.submit(run, row): row['task_key'] for row in selected}
                    for done, future in enumerate(as_completed(pending), 1):
                        try:
                            future.result()
                        except Exception as error:
                            raise RuntimeError(f'Failed on {pending[future]}') from error
                        if done % 10 == 0 or done == len(selected):
                            print(f'{done}/{len(selected)} recorded', flush=True)
                            write_report(target, selected, baselines, cap, smoke)
        finally:
            if api is not None and not smoke:
                api.close()
    print(target / 'OOD300_COMPARISON.md', flush=True)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
