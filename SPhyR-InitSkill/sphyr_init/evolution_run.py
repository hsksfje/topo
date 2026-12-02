"""Parallel experiment execution, teacher calls and paired reports."""
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
import csv
import multiprocessing
import os
from pathlib import Path
from statistics import median

import numpy as np

from .data import ROOT, dump, identity, physical, read
from .evolution_rules import (
    TEACHER_HEADER, case_id, case_rule_text, digest, evidence_row, inference_prompt, paired, profile,
    render_skill, representatives, stable_json, summary, validate_rule, version_id,
)
from .locking import atomic_replace
from .model import Pacer, credentials, request, validate_reply, validate_teacher_reply
from .solve import ProjectionError, optimize


def cpu_workers():
    count = getattr(os, 'process_cpu_count', os.cpu_count)() or 1
    if hasattr(os, 'sched_getaffinity'):
        count = min(count, len(os.sched_getaffinity(0)))
    quota = Path('/sys/fs/cgroup/cpu.max')
    if quota.is_file():
        limit, period = quota.read_text().split()
        if limit != 'max':
            count = min(count, max(1, (int(limit)+int(period)-1)//int(period)))
    return min(61, count) if os.name == 'nt' else count


def log_attempt(folder):
    path = folder/'api_attempts.json'
    attempts = read(path) if path.exists() else []

    def record(attempt):
        attempts.append(attempt)
        dump(path, attempts)

    return record


def call_grid(row, folder, rules, bundled, settings, pacer):
    from openai import APIError

    p, _, _ = physical(row)
    prompt = inference_prompt(p, rules)
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'prompt.txt').write_text(prompt, encoding='utf-8')
    response = folder/'reply.json'
    if response.exists():
        return validate_reply(read(response), prompt)
    if bundled is not None:
        density = validate_reply(bundled, prompt)
        dump(response, bundled)
        return density
    try:
        reply = request(prompt, settings, pacer, record=log_attempt(folder))
        density = validate_reply(reply, prompt)
    except APIError as exc:
        code = getattr(exc, 'status_code', None)
        # Configuration errors abort the stage so that it can be resumed after correction.
        if code in (400, 401, 403, 404, 422):
            raise RuntimeError(f'Ark configuration request failed (HTTP {code})') from None
        dump(folder/'result.json', dict(status='reply_failed', http_status=code))
        return None
    except (ValueError, TypeError, KeyError) as exc:
        dump(folder/'result.json', dict(status='reply_failed', detail=str(exc)))
        return None
    dump(response, reply)
    return density


def solve_case(row, folder, raw, cap):
    p, force, fixed = physical(row)
    try:
        result = optimize(folder, p, force, fixed, cap, raw)
    except ProjectionError as exc:
        result = dict(status='projection_failed', detail=str(exc))
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        result = dict(status='physics_failed', detail=str(exc))
    result['physical_sha256'] = identity(row)
    if result.get('physical_volume') is not None:
        result['volume_error'] = abs(result['physical_volume'] - p['volume_fraction'])
    dump(folder/'result.json', result)
    return result


def plot_case(row, folder):
    from .plots import draw

    p, _, _ = physical(row)
    for stem in ('initial', 'final'):
        source, destination = folder/f'{stem}.npz', folder/f'{stem}.png'
        if source.exists() and not destination.exists():
            status = read(folder/'result.json')['status']
            label = 'Initial density' if stem == 'initial' else (
                'Converged density' if status == 'converged' else 'Last valid density')
            with np.load(source, allow_pickle=False) as state:
                draw(destination, state['density'].reshape((64, 64), order='F'), p, label)


class Runner:
    def __init__(self, args, bundled):
        self.output = args.output
        self.cap = args.cap
        self.workers = args.workers
        self.env_file = args.env_file
        self.bundled = bundled
        self.settings = None
        self.pacer = Pacer(args.request_interval)
        self.cpu = ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn'))
        self.api = ThreadPoolExecutor(max_workers=args.api_workers)
        self.categories = {}
        self.versions = {'U': None, 'B': []}

    def close(self, interrupted):
        self.api.shutdown(wait=True, cancel_futures=interrupted)
        self.cpu.shutdown(wait=True, cancel_futures=interrupted)

    def token_settings(self):
        if self.settings is None:
            self.settings = credentials(self.env_file)
        return self.settings

    def folder(self, row, method):
        key = case_id(row)
        if method in ('U', 'B'):
            return self.output/'cases'/key/method
        if key not in self.categories:
            self.categories[key] = profile(physical(row)[0])[0]
        guidance = case_rule_text(self.categories[key], self.versions[method])
        method_dir = 'guidance-' + digest(guidance)[:24] if guidance else 'B'
        return self.output/'cases'/key/method_dir

    def evaluate(self, phase, rows, versions):
        """Submit Uniform immediately. Feed validated replies into the same CPU pool."""
        self.versions.update(versions)
        results = {method: {} for method in versions}
        cached_grids, grids, cpus, receivers = [], [], {}, defaultdict(list)
        for method, rules in versions.items():
            for row in rows:
                key = case_id(row)
                folder = self.folder(row, method)
                receivers[folder].append(method)
                if len(receivers[folder]) > 1:
                    continue
                result = folder/'result.json'
                if result.exists():
                    saved = read(result)
                    if (saved['status'] != 'reply_failed' and saved['physical_sha256'] != identity(row)):
                        raise ValueError(f'{key}: cached OC result identity differs')
                    results[method][key] = saved
                elif method == 'U':
                    cpus[self.cpu.submit(solve_case, row, folder, None, self.cap)] = row, folder
                else:
                    bundled = (self.bundled.get(row['source_task_id'])
                               if folder.name == 'B' and row['role'] == 'test_id' else None)
                    job = row, folder, rules, bundled
                    if bundled is not None or (folder/'reply.json').exists():
                        cached_grids.append(job)
                    else:
                        grids.append(job)
        for folder, methods in receivers.items():
            key = folder.parent.relative_to(self.output/'cases').as_posix()
            for method in methods[1:]:
                if key in results[methods[0]]:
                    results[method][key] = results[methods[0]][key]
        settings = self.token_settings() if grids else None
        waiting = {}
        for row, folder, rules, bundled in (*cached_grids, *grids):
            future = self.api.submit(call_grid, row, folder, rules, bundled, settings, self.pacer)
            waiting[future] = row, folder
        done = sum(map(len, results.values()))
        total = len(rows)*len(versions)
        print(f'{phase}: {done}/{total} cached, {self.workers} CPU workers', flush=True)
        while waiting or cpus:
            completed, _ = wait((*waiting,*cpus), return_when=FIRST_COMPLETED)
            for future in completed:
                if future in waiting:
                    row, folder = waiting.pop(future)
                    density = future.result()
                    if density is not None:
                        cpus[self.cpu.submit(solve_case, row, folder, density, self.cap)] = row, folder
                        continue
                    result = read(folder/'result.json')
                else:
                    row, folder = cpus.pop(future)
                    result = future.result()
                for method in receivers[folder]:
                    results[method][case_id(row)] = result
                before = done
                done += len(receivers[folder])
                if before//25 < done//25 or done == total:
                    print(f'{phase}: {done}/{total}', flush=True)
        return results

    def plots(self, rows, methods):
        futures = [self.cpu.submit(plot_case, row, folder) for row in rows
                   for folder in dict.fromkeys(self.folder(row, method) for method in methods)]
        for future in futures:
            future.result()

    def cached(self, rows, method, rules):
        self.versions[method] = rules
        results = {}
        for row in rows:
            file = self.folder(row, method)/'result.json'
            if file.exists():
                results[case_id(row)] = read(file)
        return results

    def teacher(self, destination, task, payload, validate):
        destination.mkdir(parents=True, exist_ok=True)
        prompt = TEACHER_HEADER + '\n' + task + '\n\n' + stable_json(payload)
        for trial in range(1, 4):
            folder = destination/f'attempt-{trial}'
            folder.mkdir(exist_ok=True)
            (folder/'prompt.txt').write_text(prompt, encoding='utf-8')
            path = folder/'reply.json'
            if path.exists():
                reply = read(path)
            else:
                reply = request(prompt, self.token_settings(), self.pacer, teacher=True, record=log_attempt(folder))
                dump(path, reply)
            try:
                return validate(validate_teacher_reply(reply, prompt))
            except (ValueError, KeyError) as exc:
                dump(folder/'schema_error.json', dict(error=str(exc)))
                prompt = (TEACHER_HEADER + '\n' + task + '\n\n' + stable_json(payload)
                          + '\n\nYour previous response failed validation. Correct this issue and return the complete JSON object: '
                          + str(exc))
        raise ValueError(f'Teacher schema validation failed after 3 attempts: {destination}')


def save_version(root, rules):
    folder = root/'versions'/version_id(rules)
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder/'SKILL.md').exists():
        temporary = folder/'SKILL.md.tmp'
        temporary.write_text(render_skill(rules), encoding='utf-8')
        atomic_replace(temporary, folder/'SKILL.md')
    if not (folder/'rules.json').exists():
        dump(folder/'rules.json', rules)
    return version_id(rules)


def build_initial(runner, rows, meta, base):
    groups = defaultdict(list)
    for row in rows:
        groups[meta[case_id(row)]['category']].append(row)
    categories = sorted(groups)
    collected, cited = [], set()
    folder = runner.output/'distillation'
    for category, group in sorted(groups.items()):
        picked = representatives(group, meta, base['B'], base['U'], 16)
        allowed = {case_id(row) for row in picked}
        records = [evidence_row(row, meta, base, {
            m: runner.folder(row, m) for m in base}) for row in picked]
        counts = summary({case_id(row): base['B'][case_id(row)] for row in group}, base['U'])
        payload = dict(category=category, counts=counts, cases=records)
        dump(folder/category.replace('/', '_')/'evidence.json', payload)
        if len({meta[key]['physical_group'] for key in allowed}) < 2:
            continue
        findings = runner.teacher(
            folder/category.replace('/', '_')/'analysis',
            'Compare B (bare SPhyR) with U (Uniform). Return {"rules": [...]} or {"rules": []} if evidence is weak. '
            'Use only the supplied category. Prefix each id with a short distinctive abbreviation of the category.',
            payload, lambda value: rules_from(value, [category], meta, allowed))
        collected.extend(findings)
        cited |= allowed
    if not collected:
        return []
    return runner.teacher(folder/'merge',
                          'Merge these group rules into one ordered rule library. Remove unsupported or redundant rules. '
                          'Preserve counterexamples and narrow rules as needed. Return {"rules": [...]}. Give unique IDs.',
                          dict(categories=categories, group_rules=collected),
                          lambda value: rules_from(value, categories, meta, cited))


def rules_from(value, categories, meta, allowed):
    if set(value) != {'rules'} or not isinstance(value['rules'], list):
        raise ValueError('Expected a rules array in the top-level object')
    rules = [validate_rule(r, categories, meta, allowed, require_two=True) for r in value['rules']]
    if len({r['id'] for r in rules}) != len(rules):
        raise ValueError('Duplicate rule IDs')
    return rules


def patch_rules(value, library, categories, meta, allowed, new_ids):
    if set(value) != {'patches'} or not isinstance(value['patches'], list):
        raise ValueError('Expected a patches array in the top-level object')
    rules = {rule['id']: rule for rule in library}
    old_ids, touched = set(rules), set()
    for change in value['patches']:
        if not isinstance(change, dict) or not isinstance(change.get('id'), str):
            raise ValueError('Each patch must specify a rule id')
        key, operation = change['id'], change.get('op')
        evidence = change.get('new_evidence')
        if (not isinstance(evidence, list) or not evidence
                or any(not isinstance(i, str) or i not in new_ids for i in evidence)):
            raise ValueError('Each patch requires case IDs from the new diagnosis')
        if key in touched:
            raise ValueError('Patch changes the same rule twice')
        touched.add(key)
        if operation == 'remove' and key in old_ids:
            del rules[key]
        elif (operation == 'add' and key not in old_ids) or (operation == 'replace' and key in old_ids):
            rule = validate_rule(change.get('rule'), categories, meta, allowed, require_two=operation == 'add')
            if rule['id'] != key:
                raise ValueError('Patch and rule IDs must match')
            if not set(evidence) <= set(rule['supports'] + rule['counterexamples']):
                raise ValueError('Revised rules must cite the patch evidence')
            rules[key] = rule
        else:
            raise ValueError('Invalid patch operation or unknown rule ID')
    return list(rules.values())


def propose_patch(runner, folder, rows, meta, current, library, evaluation):
    categories = sorted({item['category'] for item in meta.values()})
    selected = []
    explanation = {}
    by_category = defaultdict(list)
    for row in rows:
        by_category[meta[case_id(row)]['category']].append(row)
    for category, group in sorted(by_category.items()):
        selected.extend(representatives(group, meta, evaluation[current], evaluation['U'], 8))
        keys = {case_id(row) for row in group}
        explanation[category] = {m: summary({k: results[k] for k in keys & results.keys()}, evaluation['U'])
                                 for m, results in evaluation.items() if keys & results.keys()}
    records = [evidence_row(row, meta, evaluation, {m: runner.folder(row,m) for m in evaluation})
               for row in selected]
    new_ids = {case_id(row) for row in selected}
    old_ids = {i for rule in library for field in ('supports','counterexamples') for i in rule[field]}
    payload = dict(categories=categories, rules=library, current=current,
                   outcomes=explanation, new_diagnostics=records)
    dump(folder/'evidence.json', payload)
    return runner.teacher(
        folder/'teacher',
        'Only change rules if the new execution evidence justifies a transferable correction or improvement. '
        'Use new diagnosis cases as evidence. Return {"patches": [...]}; use [] when no change is justified. '
        'Each patch includes op (add, replace, or remove), id, and new_evidence (case ID array). '
        'For add or replace also include rule (the entire updated rule object) citing new_evidence. '
        'Remove and replace together can merge duplicate rules.',
        payload, lambda value: dict(patches=value['patches'], rules=patch_rules(
            value, library, categories, meta, old_ids | new_ids, new_ids)))


def metrics_report(runner, split, rows, results, skill, images):
    folder = runner.output/'reports'/split
    folder.mkdir(parents=True, exist_ok=True)
    names = {'U': 'Uniform', 'B': '裸 SPhyR', skill: '冻结 Skill'}
    table = ['# '+split+' · SPhyR 初态与 SIMP/OC 对照', '',
             '同题对比 Uniform。近等柔度加速要求双方真收敛、OC 步数更少，且收敛柔度差绝对值 < 1%。',
             '双赢和近等柔度加速可以同时命中。末态图对应真收敛解或最后有效密度。', '',
             '| 方法 | 真收敛 | 无可用初态 | 截尾 | 双赢率 | 明显双赢率 | 近等柔度加速率 | 加速题省步中位数 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    stats = {m: summary(rs, results['U']) for m, rs in results.items()}
    for method, s in stats.items():
        n = s['count']
        table.append(f"| {names[method]} | {s['converged']}/{n} | {s['unusable']}/{n} "
                     f"| {s['statuses'].get('censored',0)}/{n} | {s['wins']/n:.1%} | {s['strong']/n:.1%} "
                     f"| {s['fast']/n:.1%} | {s['fast_steps_median'] if s['fast_steps_median'] is not None else '—'} |")
    delta_w = stats[skill]['wins'] - stats['B']['wins']
    delta_f = stats[skill]['fast'] - stats['B']['fast']
    table += ['', f'技能版相对裸 SPhyR 的净增双赢为 {delta_w:+d} 题，净增近等柔度加速为 {delta_f:+d} 题。', '',
              '| 工况 | 方法 | 状态 | OC 步数 | 初始柔度 | C500 | 末态柔度 | 收敛柔度变化收益 | 省步 | 双赢 | 近等柔度加速 | 初态 | 末态 |',
              '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |']

    def number(value, suffix=''):
        return '—' if value is None else f'{value:.6g}{suffix}'

    records = []
    costs = defaultdict(Counter)
    charged = set()
    for row in rows:
        key = case_id(row)
        for method, rs in results.items():
            r = rs[key]
            v = paired(r, results['U'][key])
            initial_ref = results['U'][key].get('C0')
            initial_gain = (100 * (initial_ref - r['C0']) / initial_ref
                            if initial_ref and r.get('C0') is not None else None)
            case_folder = runner.folder(row, method)
            if case_folder in charged:
                costs[method]['shared'] += 1
            else:
                charged.add(case_folder)
                usage = case_folder/'api_attempts.json'
                attempts = read(usage) if usage.exists() else []
                costs[method].update(requests=len(attempts), FE=r.get('FE',0), seconds=r.get('seconds',0))
                for attempt in attempts:
                    for token in ('prompt_tokens','completion_tokens','total_tokens'):
                        costs[method][token] += (attempt.get('usage') or {}).get(token) or 0
            cells = []
            for tag in ('initial','final'):
                pic = case_folder/f'{tag}.png'
                rel = Path(os.path.relpath(pic, folder)).as_posix()
                cells.append(f'![{tag}]({rel})' if images and pic.is_file() else '—')
            records.append(dict(case=key, method=method, status=r['status'], stop_step=r.get('stop_step'),
                                C0=r.get('C0'), C500=r.get('C500'), Cfinal=r.get('Cfinal'),
                                initial_gain=initial_gain, **v))
            table.append(f"| {key} | {names[method]} | {r['status']} | {number(r.get('stop_step'))} "
                         f"| {number(r.get('C0'))} | {number(r.get('C500'))} | {number(r.get('Cfinal'))} "
                         f"| {number(v['gain'],'%')} | {number(v['saved'])} | {'是' if v['win'] else '—'} "
                         f"| {'是' if v['fast'] else '—'} | {cells[0]} | {cells[1]} |")
    table += ['', '| 方法 | API 请求（含重试） | API 总 token | 有限元求解次数 | OC 进程累计秒数 | 同题共享结果数 |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for method, cost in costs.items():
        table.append(f"| {names[method]} | {cost['requests']} | {cost['total_tokens']} "
                     f"| {cost['FE']} | {cost['seconds']:.1f} | {cost['shared']} |")
    dump(folder/'summary.json', dict(methods=stats, delta_w=delta_w, delta_f=delta_f, costs=costs))
    temporary = folder/'results.csv.tmp'
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(records[0]))
        writer.writeheader()
        writer.writerows(records)
    atomic_replace(temporary, folder/'results.csv')
    temporary = folder/'REPORT_zh.md.tmp'
    temporary.write_text('\n'.join(table)+'\n', encoding='utf-8')
    atomic_replace(temporary, folder/'REPORT_zh.md')
