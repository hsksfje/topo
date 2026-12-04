"""Train and evaluate multi-reference LLM initialization on the existing META64 v3 splits."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from dataclasses import replace
import multiprocessing
import os
import sys
from pathlib import Path
from statistics import mean
import time

PACKAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE / 'src'))

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np

from multiref_fusion import C30, STRESS, PROMPT, deterministic, material_change, render, summarize_fields, validate
from path_runner import C80, CAP, COARSE_WEIGHT, PROTOCOL, RequestPacer, coarse_compatible, path_work
from locking import LOCK_EX, LOCK_NB, flock
from portable_data import prepare_dataset, restore_resume
from initskill.methods.report07_complete_v1.actions import fixed, project
from initskill.methods.report07_complete_v1.common import ROOT, MODEL, digest, dump, keys, npz, number, read, rows, sha
from initskill.methods.report07_complete_v1.engine import context
from provider import APIRequestError, Client

DATA = PACKAGE / 'data'
OUT = PACKAGE / 'results'
PARTITION = DATA / 'PARTITION.json'
PHASES = {'smoke': 'train1000', 'pilot': 'train1000', 'train': 'train1000',
          'dev': 'train1000', 'valid': 'valid100', 'id': 'test_id300'}
ASSESSMENT = {'valid', 'id'}
ASSESSMENT_ARMS = ('bare', 'skill', 'llm_screen')
# Keep the original manifest provenance in existing training configurations.
SOURCE_MANIFESTS = ('test_cr300', 'test_id300', 'test_ood300', 'train1000', 'valid100')
SCREEN_STEPS = 30
SCREEN_PROMPT = PROMPT + (
    '\n一次提交三种不同的融合方案，各方案在参考区域、主要连接或材料分配上应有明确区别。'
    '三种方案都在任何细网格试算前确定。'
)
PHYSICS_ERRORS = (ValueError, RuntimeError, np.linalg.LinAlgError)
TEACHER = """你是初始化配方蒸馏教师。根据训练同题真实轨迹归纳可在线应用的规则。
输入有同一工况的原样、融合、LLM 重组表现。优先考虑501等效FE内的柔度、真收敛和总时间，
使用正反案例。只用生成前可见的载荷数、VF、支承数与参考差异作为条件。
输出 {"rules":[{"feature":"load_count|support_count|volume_fraction|reference_disagreement",
"op":">=|<=","threshold":0.2,"advice":"保留谁的什么结构，何时替换，改动幅度与例外",
"evidence":["工况ID","另一工况ID"]}]}，最多3条，可为空。禁止把终局或后续OC作为在线触发条件。"""
FEATURES = {'load_count': (1, 1000), 'support_count': (1, 1000),
            'volume_fraction': (0, 1), 'reference_disagreement': (0, 1)}


def task_features(payload):
    tables = np.array(list(payload['reference_fields'].values()))
    return dict(load_count=len(payload['loads']), support_count=len(payload['supports']),
                volume_fraction=payload['volume_fraction'],
                reference_disagreement=float(np.ptp(tables, axis=0).mean()))


def prepare(row, out):
    folder = out / 'references' / row['task_key']
    meta = folder / 'references.json'
    if meta.is_file():
        return read(meta)
    started = time.monotonic()
    model, p, ledger, _ = context(row, folder, PROTOCOL, dataset_root=DATA)
    coarse_ok = coarse_compatible(p)
    requested = ['PG1', C30 if coarse_ok else 'PG2', STRESS, 'U']
    if coarse_ok:
        requested.append(C80)
    fields, costs, seconds, errors = {}, {}, {}, {}
    for method in requested:
        start_cost, start_time = len(ledger.events), time.monotonic()
        try:
            model.cost_kind = 'source_reference'
            fields[method] = model.initial() if method == 'U' else fixed(model, p, method)[0]
        except PHYSICS_ERRORS as exc:
            errors[method] = str(exc)
        costs[method] = eqfe(Counter(item['kind'] for item in ledger.events[start_cost:]))
        seconds[method] = time.monotonic() - start_time
    refs = [name for name in requested[:3] if name in fields]
    if len(refs) < 2:
        if 'U' in fields:
            refs.append('U')
    if len(refs) < 2:
        raise ValueError('Fewer than two usable reference layouts')
    base = C30 if C30 in refs else refs[0]
    payload = dict(
        elements_xy=p['elements_xy'], volume_fraction=p['volume_fraction'],
        loads=[dict(xy=xy, force=force) for xy, force in zip(p['load_xy'], p['forces'])],
        supports=[dict(xy=xy, fixed_xy=axes) for xy, axes in zip(p['support_xy'], p['support_axes'])],
        reference_fields=summarize_fields(model, {name: fields[name] for name in refs}),
    )
    npz(folder / 'fields.npz', **fields)
    result = dict(payload=payload, features=task_features(payload), refs=refs, base=base,
                  planned_refs=requested[:3],
                  costs=costs, seconds=seconds, errors=errors, coarse_compatible=coarse_ok,
                  wall_seconds=time.monotonic()-started)
    dump(meta, result)
    return result


def eqfe(counts):
    return sum(counts.values()) - (1 - COARSE_WEIGHT) * counts.get('coarse_initialization', 0)


def make_field(row, out, method, recipe, source_mode, info):
    ref_folder = out / 'references' / row['task_key']
    with np.load(ref_folder / 'fields.npz', allow_pickle=False) as archive:
        if method in archive.files:
            return archive[method], dict(material_moved=0.)
        fields = {name: archive[name] for name in info['refs']}
    if source_mode == 'single':
        fields = {info['base']: fields[info['base']]}
    model, _, _, _ = context(row, ref_folder, PROTOCOL, dataset_root=DATA)
    base = fields[info['base']]
    if method == 'select_reference':
        selected = recipe['base'] if recipe is not None else info['base']
        return fields[selected], dict(material_moved=0., selected_reference=selected)
    if method == 'mean':
        x = project(model, np.mean(list(fields.values()), axis=0))
        return x, dict(material_moved=material_change(model, base, x))
    if method == 'rule':
        return deterministic(model, fields, info['base'])
    if recipe is None:
        return base, dict(material_moved=0.)
    return render(model, fields, recipe)


def request_decisions(client, out, row, info, mode, rules, count, retry_connection=False):
    if mode == 'local':
        return ([local_recipe(info)], dict(status='local_smoke', seconds=0., attempts=0,
                                          input_tokens=0, output_tokens=0))
    payload = dict(info['payload'])
    if mode == 'single':
        payload['reference_fields'] = {info['base']: payload['reference_fields'][info['base']]}
    if rules:
        payload['matched_skill_rules'] = [
            rule['advice'] for rule in rules
            if (info['features'][rule['feature']] >= rule['threshold']
                if rule['op'] == '>=' else info['features'][rule['feature']] <= rule['threshold'])
        ]
    payload['count'] = count
    prompt = SCREEN_PROMPT if mode == 'llm_screen' else PROMPT
    job = 'fusion_' + digest([row['task_key'], mode, payload, prompt])[:24]
    previous = out / 'requests' / job / 'receipt.json'
    attempt = job
    if (retry_connection and previous.is_file() and
            read(previous).get('error_type') == 'APIConnectionError'):
        attempt += '_connection_recovery'
    fields = payload['reference_fields']
    status = 'ok'
    try:
        try:
            reply = client.call(attempt, prompt, payload)
        except APIRequestError:
            replies = sorted((out/'requests').glob(f'{attempt}*/response.json'))
            truncated = any(read(p).get('choices',[{}])[0].get('finish_reason') == 'length'
                            for p in replies)
            if not truncated:
                raise
            larger = Client(out,replace(client.protocol,output_tokens=14000),client.env_file,
                            reasoning_effort=client.reasoning_effort,request_pacer=client.request_pacer)
            reply = larger.call(attempt+'_long', prompt, payload)
        variants = reply.get('candidates')
        if not isinstance(variants, list) or len(variants) != count:
            raise ValueError('Candidate count differs from request')
        result = []
        for recipe in variants:
            try:
                result.append(validate(recipe, fields))
            except (ValueError, TypeError):
                result.append(None)
        if any(r is None for r in result):
            status = 'invalid_recipe'
    except APIRequestError:
        result, status = [None] * count, 'api_failed'
    except (ValueError, TypeError):
        result, status = [None] * count, 'invalid_recipe'
    receipts = [read(p) for p in (out / 'requests').glob(f'{job}*/receipt.json')]
    return result, dict(status=status, request=job, attempts=len(receipts),
                        seconds=sum(r.get('seconds') or 0 for r in receipts),
                        input_tokens=sum((r.get('usage') or {}).get('prompt_tokens') or 0 for r in receipts),
                        output_tokens=sum((r.get('usage') or {}).get('completion_tokens') or 0 for r in receipts))


def local_recipe(info):
    p = info['payload']
    return dict(base=info['base'], strength='medium',
                regions=[dict(source=info['refs'][0], box=[0., .1, .55, .9], weight=.9)],
                links=[dict(a=p['loads'][0]['xy'], b=[.52, .48], width=.11, delta=.18)],
                patches=[dict(xy=[.72, .72], radius=.15, delta=-.08)],
                reason='Deterministic geometry for numerical smoke only.')


def history_at(history, step):
    return history[min(step, len(history)-1)]['compliance'] if history and step >= 0 else None


def oc_path(row, out, name, field, limit):
    """Use checked OC checkpoints and reuse identical designs across policy comparisons."""
    identifier = digest(field.tolist())[:24]
    folder = out / 'paths' / row['task_key'] / identifier
    save = folder / 'initial_identity.json'
    identity = dict(field_sha256=identifier, grid=[row['nx'], row['ny']])
    if not save.exists():
        dump(save, identity)
    if limit == CAP or (folder / 'result.json').is_file():
        result, history = path_work(dict(row=row), identifier, out, CAP, None,
                                    initial_field=field, dataset_root=DATA)
        if limit != CAP:
            history = history[:limit+1]
            usable = len(history) == limit+1 or result['status'] == 'converged'
            result = dict(status='prefix' if usable else 'failed',
                          stop_step=history[-1]['step'] if history else None,
                          FE_by_kind={'fine_OC': len(history)} if usable else result['FE_by_kind'],
                          error=None if usable else result.get('error'))
    else:
        prefix = path_work(dict(row=row), identifier, out, limit, None,
                           initial_field=field, dataset_root=DATA, screen_steps=limit)
        checkpoint = folder / 'CHECKPOINT.json'
        history = read(checkpoint)['history'][:limit+1] if checkpoint.is_file() else []
        result = dict(status='prefix' if prefix['valid'] or (history and not prefix['error']) else 'failed',
                      stop_step=prefix['stop_step'], FE_by_kind=prefix['FE_by_kind'], error=prefix['error'])
    return dict(name=name, field=identifier, **result), history


def score(result, history, setup_fe, setup_seconds, goal, extra_fe=0, extra_seconds=0):
    used = eqfe(result['FE_by_kind'])
    remaining = int(np.floor(501 - setup_fe - extra_fe - 1 + 1e-10))
    success = result['status'] != 'failed'
    hit = next((h for h in history if goal and h['compliance'] <= goal), None) if success else None
    hit_time = setup_seconds + extra_seconds + hit['processing_seconds'] if hit else None
    return dict(**result, setup_eqfe=setup_fe, losing_prefix_eqfe=extra_fe,
                total_eqfe=setup_fe+extra_fe+used,
                budget_converged=result['status']=='converged' and result['stop_step'] <= remaining,
                C_at_501=history_at(history, remaining) if success else None,
                hit_seconds=hit_time, reached_goal=hit is not None,
                end_to_end_seconds=setup_seconds+extra_seconds+result.get('seconds', 0.))


def run_case(row, out, phase, recipes, receipts, screen_steps):
    target = out / phase / row['task_key'] / 'result.json'
    if target.is_file():
        return read(target)
    info = prepare(row, out)
    if phase in ASSESSMENT:
        data = run_assessment_case(row, out, info, recipes, receipts)
        dump(target, data)
        return data
    fixed_names = [*info['refs'], 'U', C80]
    methods = {name: (None, '') for name in dict.fromkeys(fixed_names)
               if name == 'U' or name in info['refs'] or name not in info['errors'] and info['coarse_compatible']}
    if phase != 'smoke':
        methods.update(mean=(None, ''), rule=(None, ''))
    for mode, variants in recipes.items():
        methods[mode] = (variants[0], mode)
        # The second candidate belongs to screening. Its full trajectory is only
        # computed separately in training, where it becomes teacher evidence.
        if len(variants) > 1 and phase in ('pilot', 'train'):
            methods[mode + '_alt'] = (variants[1], mode)
    if 'bare' in recipes and phase != 'smoke':
        methods['select_reference'] = (recipes['bare'][0], 'bare')
    if phase == 'pilot':
        raw = recipes['bare'][0]
        if raw is not None:
            for strength in ('weak', 'strong'):
                methods[f'bare_{strength}'] = (dict(raw, strength=strength), 'bare')
    fields, runs, notes = {}, {}, {}
    for method, (recipe, mode) in methods.items():
        x, metadata = make_field(row, out, method, recipe, mode, info)
        fields[method] = x
        if method == 'mean':
            setup = info.get('planned_refs', info['refs'])
        elif mode == 'single':
            setup = [info['base']]
        elif mode or method == 'rule':
            setup = info.get('planned_refs', info['refs'])
        else:
            setup = [method]
        setup = list(dict.fromkeys(setup))
        api = receipts.get(mode, {})
        runs[method] = oc_path(row, out, method, x, CAP)
        notes[method] = dict(setup=setup, api=api, recipe=recipe, **metadata)
    comparison = runs.get(C80, runs[info['base']])[0]
    goal = comparison['Ccap'] * 1.01 if comparison.get('Ccap') else None
    records = {}
    for method, (result, history) in runs.items():
        note = notes[method]
        api_seconds = note['api'].get('seconds', 0)
        records[method] = score(result, history,
                                sum(info['costs'].get(k, 0.) for k in note['setup']),
                                sum(info['seconds'].get(k, 0.) for k in note['setup'])+api_seconds, goal)
        records[method].update(note)
    if phase == 'pilot':
        # Keep the first two reference candidates fixed in the replacement
        # comparison. A separate pool measures two generated layouts.
        anchor = C80 if C80 in fields else 'U'
        base = info['base']
        third = 'PG1' if base != 'PG1' else next(k for k in info['refs'] if k != 'PG1')
        pools = {'fixed_screen': [anchor, base, third], 'rule_screen': [anchor, base, 'rule']}
        for mode in ('bare', 'skill'):
            if mode in fields:
                pools[mode + '_screen'] = [anchor, base, mode]
                if len(recipes[mode]) > 1:
                    alternate = mode + '_alt'
                    if alternate not in fields:
                        fields[alternate], _ = make_field(row, out, alternate, recipes[mode][1], mode, info)
                    pools[mode + '_dual_screen'] = [anchor, mode, alternate]
        for name, members in pools.items():
            prefixes = {}
            for method in members:
                path, history = oc_path(row, out, method, fields[method], screen_steps)
                prefixes.setdefault(path['field'], (method, path, history))
            valid = [v for v in prefixes.values() if v[1]['status'] != 'failed' and v[2]]
            if not valid:
                records[name] = dict(status='failed', candidate_count=len(prefixes))
                continue
            winner, win_path, _ = min(valid, key=lambda v: (v[2][-1]['compliance'], members.index(v[0])))
            selected, history = oc_path(row, out, winner, fields[winner], CAP)
            rejected = [v for v in prefixes.values() if v[1]['field'] != win_path['field']]
            # All branches pay their initialization, including alternatives
            # that produced no valid answer or collapsed to a duplicate design.
            uses = set()
            requests = {}
            for method in members:
                note = notes.get(method, notes.get(method.removesuffix('_alt')))
                uses.update(note['setup'])
                api = note['api']
                if 'request' in api:
                    requests[api['request']] = api.get('seconds', 0.)
            lost = sum((len(hist) if path['status'] != 'failed' else
                        min(sum(path['FE_by_kind'].values()), screen_steps+1))
                       for _, path, hist in rejected)
            lost_seconds = sum(hist[-1].get('processing_seconds', 0.) if hist else 0.
                               for _, _, hist in rejected)
            records[name] = score(selected, history, sum(info['costs'].get(k, 0.) for k in uses),
                                  sum(info['seconds'].get(k, 0.) for k in uses)+sum(requests.values()),
                                  goal, lost, lost_seconds)
            records[name].update(winner=winner, candidate_count=len(prefixes), candidates=members)
    data = dict(case=row['task_key'], group=row['group_id'], goal=goal, features=info['features'],
                unavailable=info['errors'], coarse_compatible=info['coarse_compatible'], arms=records)
    dump(target, data)
    return data


def run_assessment_case(row, out, info, recipes, receipts):
    base = info['base']
    anchor = C80 if info['coarse_compatible'] and C80 not in info['errors'] else base
    x, _ = make_field(row, out, anchor, None, '', info)
    reference, _ = oc_path(row, out, anchor, x, CAP)
    goal = reference['Ccap'] * 1.01 if reference.get('Ccap') else None
    names = info.get('planned_refs', info['refs'])
    ref_fe = sum(info['costs'].get(k, 0.) for k in names)
    ref_seconds = sum(info['seconds'].get(k, 0.) for k in names)

    def render_candidate(index, recipe, mode):
        candidate = dict(index=index, recipe=recipe)
        if recipe is None:
            candidate.update(status='invalid_recipe')
            return candidate, None
        try:
            field, details = make_field(row, out, mode, recipe, 'bare', info)
            candidate.update(status='rendered', field=digest(field.tolist())[:24], **details)
            return candidate, field
        except PHYSICS_ERRORS as exc:
            candidate.update(status='render_failed', error=str(exc))
            return candidate, None

    def failed(method, extra_fe=0, extra_seconds=0.):
        api = receipts[method]
        return dict(status='failed', api=api, reached_goal=False, budget_converged=False,
                    setup_eqfe=ref_fe, losing_prefix_eqfe=extra_fe, total_eqfe=ref_fe+extra_fe,
                    end_to_end_seconds=ref_seconds+api['seconds']+extra_seconds)

    records = {}
    for mode in ('bare', 'skill'):
        recipe, = recipes[mode]
        candidate, field = render_candidate(1, recipe, mode)
        if field is None:
            records[mode] = dict(failed(mode), candidate=candidate)
            continue
        result, history = oc_path(row, out, mode, field, CAP)
        records[mode] = dict(
            score(result, history, ref_fe, ref_seconds+receipts[mode]['seconds'], goal),
            api=receipts[mode], candidate=candidate, material_moved=candidate['material_moved'])

    mode = 'llm_screen'
    candidates, prefixes = [], {}
    # Render all three LLM proposals before any fine-grid screening begins.
    for index, recipe in enumerate(recipes[mode], 1):
        candidate, field = render_candidate(index, recipe, mode)
        candidates.append((candidate, field))
    for candidate, field in candidates:
        if field is None:
            continue
        key = candidate['field']
        if key in prefixes:
            candidate.update(status='duplicate_layout', duplicate_of=prefixes[key][0])
            continue
        index = candidate['index']
        result, history = oc_path(row, out, f'{mode}_{index}', field, SCREEN_STEPS)
        numerically_valid = result['status'] != 'failed' and len(history) == SCREEN_STEPS + 1
        candidate.update(status='prefix_valid' if numerically_valid else 'prefix_failed',
                         C30=history[-1]['compliance'] if numerically_valid else None,
                         FE_by_kind=result['FE_by_kind'], error=result.get('error'))
        prefixes[key] = index, candidate, field, history
    ranked = sorted((row for row in prefixes.values() if row[1]['status']=='prefix_valid'),
                    key=lambda row: (row[1]['C30'], row[0]))
    winner = ranked[0][0] if ranked else None
    rejected = [entry for entry in prefixes.values() if entry[0] != winner]
    lost_fe = sum(eqfe(c['FE_by_kind']) for _,c,_,_ in rejected)
    lost_seconds = sum(h[-1].get('processing_seconds', 0.) for _,_,_,h in rejected if h)
    if ranked:
        _, chosen, field, _ = ranked[0]
        result, history = oc_path(row, out, f'{mode}_{winner}', field, CAP)
        screen = dict(score(result, history, ref_fe, ref_seconds+receipts[mode]['seconds'],
                            goal, lost_fe, lost_seconds))
        screen.update(api=receipts[mode], material_moved=chosen['material_moved'])
    else:
        screen = failed(mode, lost_fe, lost_seconds)
    screen.update(winner=winner, candidates=[c for c,_ in candidates],
                  distinct_layouts=len(prefixes), valid_prefixes=len(ranked))
    records[mode] = screen
    return dict(case=row['task_key'], group=row['group_id'], goal=goal, arms=records,
                unavailable=info['errors'], goal_reference=anchor,
                goal_reference_result=reference, coarse_compatible=info['coarse_compatible'])


def choose_sample(phase, manifest):
    if phase not in ('smoke', 'pilot', 'dev'):
        return manifest
    partition = read(PARTITION)
    ids = set(partition['dev' if phase == 'dev' else 'evidence'])
    selected = [row for row in manifest if row['task_key'] in ids]
    if phase == 'dev':
        return selected
    # Spread the implementation pilot over the existing VF range.
    ordered = sorted(selected, key=lambda row: (row['volume_fraction'], row['group_id']))
    count = 8 if phase == 'smoke' else 48
    planned = [ordered[int((i + .5) * len(ordered) / count)] for i in range(count)]
    if phase == 'pilot':
        # The first eight are used for the live-prompt check before the rest.
        first = set(row['task_key'] for row in planned[::6])
        return [row for row in planned if row['task_key'] in first] + [
            row for row in planned if row['task_key'] not in first]
    return planned


def summarize(results, phase, count, out):
    grouped = {}
    for row in results:
        for name, result in row['arms'].items():
            grouped.setdefault(name, []).append(result)
    arms = {}
    for name, values in grouped.items():
        arms[name] = dict(n=len(values), converged=sum(v['status']=='converged' for v in values),
                          failed=sum(v['status']=='failed' for v in values),
                          budget_converged=sum(v.get('budget_converged',False) for v in values),
                          reached_goal=sum(v.get('reached_goal',False) for v in values),
                          provider_success=sum(v.get('api',{}).get('status')=='ok' for v in values),
                          modified=sum(v.get('material_moved',0.)>1e-6 for v in values))
        for metric in ('total_eqfe', 'end_to_end_seconds', 'hit_seconds', 'material_moved',
                       'losing_prefix_eqfe'):
            observations = [v[metric] for v in values if v.get(metric) is not None]
            arms[name][f'mean_{metric}'] = mean(observations) if observations else None
    pairs = {}
    for method, control in (('bare', 'rule'), ('skill', 'rule'), ('skill', 'bare'),
                            ('bare', 'select_reference'), ('bare', C80), ('skill', C80),
                            ('llm_screen', 'bare'), ('llm_screen', 'skill'),
                            ('bare_screen','fixed_screen'), ('skill_screen','fixed_screen'),
                            ('skill_dual_screen','fixed_screen')):
        both = [(r['arms'][method], r['arms'][control]) for r in results
                if method in r['arms'] and control in r['arms']]
        improvements = [100*(1-a['C_at_501']/b['C_at_501']) for a,b in both
                        if a.get('C_at_501') is not None and b.get('C_at_501')]
        if both:
            paired_hit = [a['hit_seconds']-b['hit_seconds'] for a,b in both
                          if a.get('hit_seconds') is not None and b.get('hit_seconds') is not None]
            pairs[method+' vs '+control] = dict(n=len(both), quality_pairs=len(improvements),
                mean_C_gain_pct=mean(improvements) if improvements else None,
                gain_gt_1=sum(v>1 for v in improvements), loss_gt_1=sum(v<-1 for v in improvements),
                quality_regression_rate=sum(v<-1 for v in improvements)/len(improvements)
                if improvements else None,
                paired_hit_cases=len(paired_hit),
                mean_paired_hit_seconds_difference=mean(paired_hit) if paired_hit else None,
                budget_convergence_gain=sum(a.get('budget_converged',False)-b.get('budget_converged',False)
                                            for a,b in both),
                goal_rate_gain=sum(a.get('reached_goal',False)-b.get('reached_goal',False) for a,b in both))
    stats = dict(phase=phase, completed=len(results), expected=count, arms=arms, paired=pairs)
    dump(out / phase / 'SUMMARY.json', stats)
    return stats


def phase_run(args, client):
    phase, out = args.phase, args.output
    manifest = rows(DATA / 'manifests' / (PHASES[phase] + '.jsonl'))
    full = choose_sample(phase, manifest)
    if args.start and phase != 'train':
        raise ValueError('Only full training supports starting at an offset')
    selected = full[args.start:args.start+args.limit] if args.limit else full[args.start:]
    rules = []
    if phase == 'dev' or phase in ASSESSMENT:
        path = out / ('RULES.json' if phase == 'dev' else 'FROZEN.json')
        if not path.is_file():
            raise ValueError(f'Missing {path.name}, run distill or freeze first')
        rules = read(path)['rules']
    cfg = dict(phase=phase, cases=[r['task_key'] for r in full], model=MODEL, effort=args.effort, cap=CAP,
               seed=20261204, prefix=args.prefix, protocol=PROTOCOL.json(), rules=rules,
               manifests={n:sha(DATA/'manifests'/f'{n}.jsonl') for n in SOURCE_MANIFESTS})
    if phase in ASSESSMENT:
        cfg['prefix'] = SCREEN_STEPS
        cfg['assessment'] = {'bare': 1, 'skill': 1, 'llm_screen': 3}
    path = out/phase/'CONFIG.json'
    if path.is_file():
        previous = read(path)
        # The first smoke configuration predated the effort field and used no API.
        if phase == 'smoke' and 'effort' not in previous:
            previous['effort'] = 'low'
        if previous != cfg:
            raise ValueError('Experiment identity changed. Use a new output directory.')
    dump(path, cfg)
    done = [read(out/phase/r['task_key']/'result.json') for r in full
            if (out/phase/r['task_key']/'result.json').is_file()]
    seen = {r['case'] for r in done}

    def make_requests(row, info):
        recipe, receipts = {}, {}
        if phase in ASSESSMENT:
            modes = {'bare': 1, 'skill': 1, 'llm_screen': 3}
        else:
            modes = {'smoke': {'local': 1}, 'pilot': {'single': 1, 'bare': 2},
                     'train': {'bare': 2}, 'dev': {'single': 1, 'bare': 2, 'skill': 2}}[phase]
        for mode, count in modes.items():
            recipe[mode], receipts[mode] = request_decisions(client, out, row, info, mode,
                                                            rules if mode=='skill' else [], count,
                                                            args.retry_connection)
        return recipe, receipts

    def collect(future, key):
        try:
            return future.result()
        except PHYSICS_ERRORS as exc:
            # Unsupported boundary conditions remain in the requested denominator.
            arms = {mode: dict(status='failed', error=str(exc)) for mode in ASSESSMENT_ARMS
                    if phase in ASSESSMENT}
            return dict(case=key, arms=arms, error=str(exc))

    print(f'{phase}: {len(seen)}/{len(full)} settled before run, processing {len(selected)} requested', flush=True)
    queue = iter(r for r in selected if r['task_key'] not in seen)
    window = args.inflight or max(2*args.workers,4*args.api_workers)
    pending = {}

    def record(row, result):
        key = row['task_key']
        if 'error' in result:
            dump(out/phase/key/'result.json', result)
        done.append(result)
        main = result['arms'].get('local' if phase=='smoke' else 'bare', {})
        detail = main.get('api',{}).get('status','unavailable')
        print(f'{phase} {len(done)}/{len(full)} {key} {detail} {main.get("status",result.get("error"))}', flush=True)
        if len(done)%5==0:
            summarize(done,phase,len(full),out)

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as cpu:
        with ThreadPoolExecutor(max_workers=args.api_workers) as api:
            def enqueue():
                row = next(queue,None)
                if row is not None:
                    pending[cpu.submit(prepare,row,out)] = ('reference',row)

            for _ in range(window):
                enqueue()
            while pending:
                ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in ready:
                    stage,row = pending.pop(future)
                    key=row['task_key']
                    if stage=='request':
                        variants,receipts=future.result()
                        numerical=cpu.submit(run_case,row,out,phase,variants,receipts,args.prefix)
                        pending[numerical]=('solve',row)
                        continue
                    result=collect(future,key)
                    if stage=='reference' and 'error' not in result:
                        request=api.submit(make_requests,row,result)
                        pending[request]=('request',row)
                        continue
                    record(row,result)
                    enqueue()
    return summarize(done,phase,len(full),out)


def distill(args, client, full=False, development_passed=None):
    out = args.output
    part = read(PARTITION)
    allowed = set(part['evidence'] + part['dev'] if full else part['evidence'])
    paths = [out/'train'/key/'result.json' for key in sorted(allowed)]
    if not all(p.is_file() for p in paths):
        raise ValueError('Distillation requires all selected Train1000 comparison records')
    records = []
    for path in paths:
        row = read(path)
        arms = {name:{k:res.get(k) for k in ('C_at_501','budget_converged','total_eqfe',
                                             'end_to_end_seconds','material_moved','recipe')}
                for name,res in row['arms'].items()
                if name in ('bare','bare_alt','rule',C80,C30,'PG1')}
        if arms:
            records.append(dict(case=row['case'], features=row['features'], arms=arms))
    proposed = []
    for start in range(0,len(records),40):
        group = records[start:start+40]
        package = dict(cases=group)
        reply = client.call('teacher_'+digest(package)[:24], TEACHER, package)
        proposed.extend(reply.get('rules',[]))
    payload = dict(rules=proposed, max_rules=5)
    result = client.call('improve_skill_'+digest(payload)[:24],
        '将各训练分组的规则去重合并，选择至多5条对新工况可见、证据明确的规则。保留字段，不编造证据。'
        '允许空规则。返回 {"rules":[...]}。',payload)
    validated = []
    known = {r['case'] for r in records}
    for rule in result.get('rules',[])[:5]:
        try:
            keys(rule,('feature','op','threshold','advice','evidence'))
            if rule['feature'] not in FEATURES or rule['op'] not in ('>=','<='):
                continue
            number(rule['threshold'],*FEATURES[rule['feature']])
            if (not isinstance(rule['advice'],str) or not 1<=len(rule['advice'])<=450
                    or not isinstance(rule['evidence'],list) or len(set(rule['evidence']))<2
                    or not set(rule['evidence'])<=known):
                continue
        except (ValueError,TypeError):
            continue
        validated.append(rule)
    dump(out/('FROZEN.json' if full else 'RULES.json'),
         dict(rules=validated, evidence_cases=len(records), eligible_cases=len(allowed),
              development_passed=development_passed))


def gate(out, phase):
    stats = read(out/phase/'SUMMARY.json')
    pair = stats['paired'].get('skill vs bare', {})
    passed = (stats['completed']==stats['expected'] and
              pair.get('quality_pairs',0)>=.9*stats['expected'] and
              pair.get('gain_gt_1',0)>pair.get('loss_gt_1',0) and
              pair.get('budget_convergence_gain',-1)>=0 and
              (phase != 'dev' or pair.get('goal_rate_gain',-1)>=0))
    dump(out/phase/'GATE.json', dict(passed=passed, comparison=pair))
    return passed


def campaign(args, client):
    out = args.output
    plan = [('smoke', None), ('pilot', 8), ('pilot', None), ('train', None),
            ('distill', None), ('dev', None), ('freeze', None), ('valid', None),
            ('id', None)]
    for phase, limit in plan:
        dump(out/'CAMPAIGN.json',dict(status='running',phase=phase,limit=limit,
                                      model=MODEL,effort=args.effort))
        args.phase, args.limit, args.start = phase, limit, 0
        try:
            if phase == 'distill':
                if not (out/'RULES.json').is_file():
                    distill(args,client)
            elif phase == 'freeze':
                passed = gate(out,'dev')
                if not (out/'FROZEN.json').is_file():
                    distill(args,client,full=True,development_passed=passed)
            else:
                if phase == 'pilot' and limit == 8:
                    manifest = rows(DATA/'manifests/train1000.jsonl')
                    preflight = choose_sample('pilot',manifest)[0]
                    info = prepare(preflight,out)
                    _, receipt = request_decisions(client,out,preflight,info,'bare',[],2,
                                                   args.retry_connection)
                    if receipt['status'] == 'api_failed':
                        raise RuntimeError('Live model preflight did not return a response')
                summary = phase_run(args,client)
                if phase == 'smoke' and summary['arms'].get('local',{}).get('n') != 8:
                    raise RuntimeError('Numerical pilot did not complete all eight cases')
                if phase == 'pilot' and limit == 8:
                    results = summary['arms'].get('bare',{})
                    if (results.get('provider_success',0) < 7 or
                            results.get('modified',0) < 6 or results.get('failed',8)>0):
                        raise RuntimeError('Live pilot did not pass provider and numerical checks')
                if phase == 'pilot' and limit is None:
                    results = summary['arms'].get('bare',{})
                    if results.get('provider_success',0)<.85*summary['expected']:
                        raise RuntimeError('Provider coverage dropped below 85% in the pilot')
                if phase == 'valid':
                    gate(out,'valid')
        except KeyboardInterrupt:
            dump(out/'CAMPAIGN.json',dict(status='paused',phase=phase,limit=limit,model=MODEL,effort=args.effort))
            raise
        except Exception as exc:
            dump(out/'CAMPAIGN.json',dict(status='interrupted',phase=phase,limit=limit,error=str(exc)))
            raise
    dump(out/'CAMPAIGN.json',dict(status='complete',phase='id',model=MODEL,effort=args.effort))


def cpu_workers():
    if hasattr(os, 'sched_getaffinity'):
        value = len(os.sched_getaffinity(0))
    else:
        value = getattr(os, 'process_cpu_count',os.cpu_count)() or 1
    return min(61,value) if os.name=='nt' else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=(*PHASES, 'distill', 'freeze', 'campaign', 'prepare', 'status'))
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--env-file',type=Path,default=PACKAGE/'.env.zj')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--workers',type=int,default=cpu_workers())
    parser.add_argument('--api-workers',type=int,default=4)
    parser.add_argument('--api-interval',type=float,default=8.)
    parser.add_argument('--inflight',type=int)
    parser.add_argument('--fresh',action='store_true',help='Do not import the shipped resume state')
    parser.add_argument('--prefix',type=int,default=30,choices=(5,10,30))
    parser.add_argument('--effort',choices=('low','none'),default='low')
    parser.add_argument('--retry-connection',action='store_true',
                        help='Use one separately recorded retry for a connection failure')
    args = parser.parse_args()
    if (args.start<0 or min(args.workers,args.api_workers,args.limit or 1,args.inflight or 1)<1
            or args.api_interval<0 or os.name=='nt' and args.workers>61):
        parser.error('Invalid worker or sample bounds')
    if args.phase=='status':
        status=args.output/'CAMPAIGN.json'
        print(read(status) if status.is_file() else {'status':'not_started'})
        for phase in ('smoke','pilot','train','dev','valid','id'):
            folder=args.output/phase
            count=len(list(folder.glob('*/*/result.json')))
            if count:
                print(f'{phase}: {count} case results')
        return
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'RUN.lock').open('a+') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        prepare_dataset(DATA)
        if not args.fresh:
            snapshot=restore_resume(PACKAGE,args.output)
            print(f'Resume snapshot: {snapshot["train_count"]}/1000 saved, {snapshot["files_restored"]} files in import',flush=True)
        if args.phase=='prepare':
            return
        client = (None if args.phase=='smoke' else
                  Client(args.output,replace(PROTOCOL,output_tokens=7000),args.env_file,
                         reasoning_effort=args.effort, request_pacer=RequestPacer(args.api_interval)))
        if args.phase=='campaign':
            campaign(args,client)
        elif args.phase=='distill':
            distill(args,client)
        elif args.phase=='freeze':
            if not gate(args.output,'dev'):
                raise ValueError('Development Skill gate did not pass')
            distill(args,client,full=True,development_passed=True)
        else:
            if args.phase == 'id':
                valid = read(args.output/'valid/SUMMARY.json')
                if valid['completed'] != valid['expected']:
                    raise ValueError('Complete Valid100 before ID300')
            phase_run(args,client)


if __name__=='__main__':
    multiprocessing.freeze_support()
    main()
