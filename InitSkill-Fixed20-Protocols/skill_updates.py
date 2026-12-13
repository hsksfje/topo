"""Create evidence summaries and apply auditable updates to the Skill rules."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from random import Random
from zipfile import ZipFile
import json
import re

from distill import SLOTS, render_skill, teacher_result, text_file
from initskill.methods.report07_complete_v1.common import dump, read, sha
from capped import steps, terminal
from teacher_rules import legacy_response, partition, render_text, repair_lessons

SECTIONS = dict(zip(('reference_selection', 'layout_editing', 'feedback_revision'), SLOTS))
ARCHIVED_ARMS = ('U', 'PG1', 'COARSE30_MPC', 'STRESS_TRAJ_B025', 'COARSE80_MPC', 'mean', 'rule', 'select_reference', 'bare', 'bare_alt')
OFFLINE_SIGNALS = re.compile(
    r'\b(?:converg(?:ed|ence|ing)|censor(?:ed|ing)?|c[_ -]?(?:501|500|cap|final)|'
    r'co[- ]?best|stop(?:ping)? step|total (?:equivalent )?fe|uniform(?: baseline)?)\b'
    r'|真收敛|已收敛|收敛步|收敛时|截尾|终点柔度|最终柔度|等效\s*FE|均匀基线', re.I)
PREFIX_SIGNALS = re.compile(
    r'\b(?:c[_ -]?(?:0|5|10|20|30)|(?:previous|earlier|prior) candidate|'
    r'(?:fe|short.run) (?:prefix|feedback)|density30)\b|前缀|试算反馈|上一候选|前一候选', re.I)


def validate_online_rule(section, text):
    parts = [part.strip() for part in text.split('→')]
    if len(parts) != 3 or not all(parts):
        raise ValueError('Rule text must have condition → action → exception')
    if OFFLINE_SIGNALS.search(text):
        raise ValueError('A deployed rule refers to an offline outcome')
    if section != 'feedback_revision' and PREFIX_SIGNALS.search(text):
        raise ValueError('A rule used in candidate 1 cannot require an FE prefix')



def train_panel(rows, size=200, seed=20261209):
    strata = defaultdict(list)
    for row in sorted(rows, key=lambda item: item['group_id']):
        strata[(row['vf_bin'], row['load_nodes'] > 1)].append(row)
    quotas = {k: len(v) * size // len(rows) for k, v in strata.items()}
    order = sorted(strata, key=lambda k: (-(len(strata[k]) * size % len(rows)), k))
    for key in order[:size - sum(quotas.values())]:
        quotas[key] += 1
    rng = Random(seed)
    panel = [row for key in sorted(strata) for row in rng.sample(strata[key], quotas[key])]
    return panel, [dict(vf_bin=k[0], multi_load=k[1], available=len(strata[k]), quota=quotas[k])
                   for k in sorted(strata)]


def historical(zip_path, rows, data):
    from initskill.methods.report07_complete_v1.engine import physical
    output = []
    with ZipFile(zip_path) as archive:
        for row in rows:
            item = json.loads(archive.read(row['source_task_id'] + '.json'))
            if (item['case'], item['group']) != (row['task_key'], row['group_id']):
                raise ValueError(f"History identity mismatch: {row['task_key']}")
            boundary = physical(row, dataset_root=data)
            arms = {}
            for name in ARCHIVED_ARMS:
                record = item['arms'].get(name)
                if not record:
                    continue
                if name.startswith('bare') and record.get('api', {}).get('status') != 'ok':
                    continue
                arms[name] = {k: record.get(k) for k in
                              ('recipe', 'material_moved', 'C_at_501', 'Ccap',
                               'stop_step', 'status', 'budget_converged', 'total_eqfe')}
            output.append(dict(case_id=item['case'], features=item['features'],
                               loads=list(zip(boundary['load_xy'], boundary['forces'])),
                               supports=list(zip(boundary['support_xy'], boundary['support_axes'])),
                               trajectories={k: dict(v, T500=steps(v)) for k,v in arms.items()}, observed_feedback=False))
    return output


def compact_result(record):
    candidates = []
    for c in record.get('candidates', []):
        prefix = c.get('prefix', {})
        fe = prefix.get('feedback') or {}
        step = 30 if 'C30' in fe else 0
        fields = (f'strain_energy_share{step}', f'compliance_sensitivity_share{step}')
        hot = set()
        for field in fields:
            grid = fe.get(field, [])
            ranked = sorted(((v, x, y) for y, line in enumerate(grid) for x, v in enumerate(line)),
                            reverse=True)
            hot.update((x, y) for _, x, y in ranked[:2])
        spatial = [dict(x=x, y=y, density0=c['density0'][y][x],
                        density_at_probe=fe[f'density{step}'][y][x], energy=fe[fields[0]][y][x],
                        sensitivity=fe[fields[1]][y][x]) for x, y in sorted(hot)]
        candidates.append(dict(index=c['index'], recipe=c.get('recipe'),
                               material_moved=c.get('material_moved'),
                               prefix_status=prefix.get('status'), probe_step=step if fe else None,
                               C={k: fe[k] for k in ('C0', 'C10', 'C20', 'C30') if k in fe},
                               spatial_cells_8x8=spatial))
    return dict(winner=record.get('winner'), candidates=candidates,
                C_at_501=record['C_at_501'], C_cap=record.get('C_cap'),
                stop_step=record.get('stop_step'), T500=steps(record,record.get('cap',500)), status=record['status'],
                total_eqfe=record['total_eqfe'], budget_converged=record['budget_converged'],
                request_status=[r['status'] for r in record.get('requests', [])])


def objective_row(record, uniform):
    both = record['status'] == uniform['status'] == 'converged'
    relative = (100*(terminal(record)/terminal(uniform)-1)
                if both and terminal(record) is not None and terminal(uniform) is not None else None)
    cap = record.get('cap',500)
    return dict(T500=steps(record,cap), delta_T500_vs_uniform=steps(record,cap)-min(cap,steps(uniform)),
                relative_final_compliance_vs_uniform_pct=relative,
                status=record['status'])


def live_evidence(rows, history, bare, current, previous=None):
    for row in rows:
        case_id = row['task_key']
        seed = history[case_id]
        record = current[case_id]
        baseline = bare[case_id]
        uniform = seed['trajectories']['U']
        pair = dict(case_id=case_id, features=seed['features'], loads=seed['loads'],
                    supports=seed['supports'], uniform=uniform, baseline=compact_result(baseline),
                    current=compact_result(record))
        comparison = previous[case_id] if previous else baseline
        if previous:
            pair['parent'] = compact_result(comparison)
        pair['objective'] = dict(
            current=objective_row(record, uniform),
            baseline=objective_row(baseline, uniform),
            comparison='parent' if previous else 'bare',
            delta_T500=steps(record,record.get('cap',500))-steps(comparison,comparison.get('cap',500)),
            lost_convergence=comparison['status']=='converged' and record['status']!='converged',
        )
        if previous:
            pair['objective']['parent'] = objective_row(comparison, uniform)
        pair['observed_feedback'] = any(
            any('C0' in prior.get('prefix',{}) for prior in candidate.get('observed',[]))
            and candidate.get('recipe') is not None for candidate in record.get('candidates',[]))
        yield pair


def evidence_ids(evidence):
    ids = {item['case_id'] for item in evidence}
    return {key: ({item['case_id'] for item in evidence if item['observed_feedback']}
                  if key == 'feedback_revision' else ids) for key in SECTIONS}


def check_lesson(item, allowed, *, legacy=False, compact=False):
    keys = {'section', 'support_ids', 'counterexample_ids'}
    if not isinstance(item, dict) or set(item) != keys | ({'text'} if legacy else {'rule', 'evidence_note'}):
        raise ValueError('Expected section, rule, evidence_note, and case IDs')
    section = item['section']
    if section not in allowed:
        raise ValueError('Invalid rule section')
    if legacy:
        if not isinstance(item['text'], str):
            raise ValueError('Legacy text is missing')
        parts = [part.strip() for part in item['text'].split('→')]
        if len(parts) != 3:
            raise ValueError('Legacy text lacks three separate fields')
        rule = dict(zip(('condition', 'action', 'exception'), parts))
    else:
        rule = item['rule']
        if not isinstance(item['evidence_note'], str):
            raise ValueError('Expected separate offline evidence_note')
    text = render_text(rule)
    validate_online_rule(section, text)
    for key in ('support_ids', 'counterexample_ids'):
        ids = item[key]
        if not isinstance(ids, list) or not all(isinstance(i, str) and i in allowed[section] for i in ids):
            raise ValueError('Lesson cites an unavailable case')
        if compact and len(ids) > 5:
            raise ValueError('Choose at most five representative case IDs per list')
    if not item['support_ids']:
        raise ValueError('Lesson needs supporting cases')
    if compact and len(text) > 550:
        raise ValueError('Keep compact rule text within 550 characters')
    return {**{k: item[k] for k in ('section', 'support_ids', 'counterexample_ids')},
            'rule': rule, 'evidence_note': item.get('evidence_note', '')}


def process_lessons(api, folder, label, prompt, repair_prompt, model, payload, allowed,
                    budget, *, legacy_folder=None, legacy_model=None, compact=False):
    def check(item, *, legacy=False):
        return check_lesson(item, allowed, legacy=legacy, compact=compact)

    initial = None
    if legacy_folder is not None:
        initial = legacy_response(legacy_folder/'requests'/label, payload, legacy_model or model, check)
    if initial is None:
        def validate(item):
            items = item['lessons']
            if compact and isinstance(items, list) and len(items) > 5:
                raise ValueError('Consolidate into at most five lessons')
            return partition(items, check)

        initial = (teacher_result(api, folder, label, prompt, payload, validate, model, budget),
                   'new_teacher_response')
    return repair_lessons(api, folder, label, repair_prompt, model, payload, allowed, check, initial)


def summaries(api, folder, prompt, repair_prompt, model, phase, evidence, workers, *, legacy_folder=None, legacy_model=None):
    batch_size = 20 if phase == 'P0_HISTORY' else 10

    def work(start):
        batch = evidence[start:start + batch_size]
        allowed = evidence_ids(batch)
        payload = dict(phase=phase, paired_rollouts=batch,
                       eligible_case_ids={k: sorted(v) for k, v in allowed.items()})
        return process_lessons(api, folder, f'lessons_{start // batch_size:03d}', prompt, repair_prompt,
                               model, payload, allowed, 7000, legacy_folder=legacy_folder,
                               legacy_model=legacy_model)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        output = [lesson for batch in pool.map(work, range(0, len(evidence), batch_size)) for lesson in batch]
    dump(folder/'LESSONS.json', output)
    if not output and any(read(f).get('remaining_errors')
                          for f in (folder/'batch_audit').glob('lessons_*.json')):
        raise RuntimeError(f'{phase} has no usable rules after repair; see {folder/"batch_audit"}')
    return output


def condense(api, folder, prompt, repair_prompt, model, phase, lessons, evidence, workers):
    """Reduce batch-level hypotheses without turning every lesson into a Skill rule."""
    index = {item['case_id']: item for item in evidence}
    by_section = {section: [] for section in SECTIONS}
    for lesson in lessons:
        by_section[lesson['section']].append(lesson)

    def outcomes(item):
        names = ('uniform', 'baseline', 'current', 'parent')
        arms = item.get('trajectories') or {name: item[name] for name in names if name in item}
        return {name: [arm.get(k) for k in ('T500', 'status', 'total_eqfe')] + [terminal(arm)]
                for name, arm in arms.items() if arm}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for section, entries in by_section.items():
            level = 0
            while len(entries) > 5:
                def merge(start):
                    chunk = entries[start:start + 16]
                    ids = {i for lesson in chunk for k in ('support_ids', 'counterexample_ids') for i in lesson[k]}

                    payload = dict(phase=phase, section=section, lessons=chunk,
                                   columns=['T500', 'status', 'total_eqfe', 'final_or_capped_compliance'],
                                   paired_outcomes={i: outcomes(index[i]) for i in sorted(ids)})
                    return process_lessons(api, folder, f'condense_{section}_{level}_{start // 16:03d}',
                                           prompt, repair_prompt, model, payload, {section: ids},
                                           4000, compact=True)

                entries = [lesson for batch in pool.map(merge, range(0, len(entries), 16)) for lesson in batch]
                level += 1
            by_section[section] = entries
    output = [lesson for entries in by_section.values() for lesson in entries]
    dump(folder/'CONDENSED.json', output)
    return output


def apply_patch(parent, patch, metadata, allowed, prefix):
    if set(patch) != {*metadata, 'operations'} or any(patch[k] != v for k, v in metadata.items()):
        raise ValueError('Patch metadata does not identify the current parent')
    operations = patch['operations']
    if not isinstance(operations, list):
        raise ValueError('operations must be an array')
    rules = deepcopy(parent)
    occupied = {rule['id'] for section in rules.values() for rule in section}
    touched = set()
    for op in operations:
        if op.get('section') not in SECTIONS or op.get('op') not in ('append', 'insert_after', 'replace', 'delete'):
            raise ValueError('Unknown operation or protected section')
        action, section, rule_id = op['op'], op['section'], op['rule_id']
        keys = {'op', 'section', 'rule_id', 'reason', 'expected_behavior', 'support_ids', 'counterexample_ids'}
        if action != 'delete':
            keys.add('rule')
        if action == 'insert_after':
            keys.add('anchor_id')
        if set(op) != keys or rule_id in touched:
            raise ValueError('Unexpected fields or conflicting operations')
        touched.add(rule_id)
        for key in ('reason', 'expected_behavior'):
            if not isinstance(op[key], str) or not op[key].strip():
                raise ValueError(f'{key} is required')
        for key in ('support_ids', 'counterexample_ids'):
            if (not isinstance(op[key], list) or not all(isinstance(i, str) for i in op[key])
                    or not set(op[key]) <= allowed[section]):
                raise ValueError('References must be eligible training case IDs')
        if not op['support_ids']:
            raise ValueError('Each operation requires supporting evidence')
        target = rules[SECTIONS[section]]
        indexes = {rule['id']: i for i, rule in enumerate(target)}
        if action in ('append', 'insert_after'):
            if rule_id in occupied or not re.fullmatch(re.escape(prefix) + r'[1-9][0-9]*', rule_id):
                raise ValueError('New rule IDs must be distinct and start with the candidate prefix')
            occupied.add(rule_id)
        elif rule_id not in indexes:
            raise ValueError('Unknown rule ID in target section')
        if action == 'delete':
            del target[indexes[rule_id]]
            continue
        try:
            text = render_text(op['rule'])
            validate_online_rule(section, text)
        except ValueError as exc:
            raise ValueError(f'{rule_id}: {exc}') from exc
        rule = dict(id=rule_id, text=text.strip())
        if action == 'replace':
            target[indexes[rule_id]] = rule
        elif action == 'append':
            target.append(rule)
        else:
            if op['anchor_id'] not in indexes:
                raise ValueError('Unknown insertion anchor in target section')
            target.insert(indexes[op['anchor_id']] + 1, rule)
    for section in rules.values():
        if len({r['text'] for r in section}) != len(section):
            raise ValueError('Duplicate rule text in section')
    return rules


def propose(api, folder, prompt, repair_prompt, model, phase, name, parent, lessons, evidence, rejections):
    allowed = evidence_ids(evidence)
    meta = dict(round=phase, parent_version=parent['name'], parent_sha256=parent['sha256'])
    prefix = name + '-'
    compact_rejections = [
        dict(decision=r['decision'], changes=[dict(section=o['section'], op=o['op'],
                                                  rule_id=o['rule_id'], rule=o.get('rule'))
                                              for o in r.get('operations', [])])
        for r in rejections[-2:]
    ]
    payload = dict(**meta, new_rule_id_prefix=prefix, current_skill=parent['text'],
                   objective='Minimize full-panel capped OC iterations (500 for nonconvergence or failure); respect Uniform final convergence compliance and convergence coverage.',
                   current_rules={k: parent['rules'][v] for k, v in SECTIONS.items()},
                   candidate_rules=lessons, rejected_changes=compact_rejections,
                   eligible_case_ids={k: sorted(v) for k, v in allowed.items()})

    def validate(patch):
        apply_patch(parent['rules'], patch, meta, allowed, prefix)
        return patch

    def draft(patch):
        try:
            return dict(patch=validate(patch), error=None)
        except (ValueError, KeyError, TypeError) as exc:
            return dict(patch=patch, error=str(exc))

    if lessons:
        result = teacher_result(api, folder, 'version_patch', prompt, payload, draft, model, 12000)
        patch = result['patch']
        if result['error']:
            payload = dict(payload, task='repair_patch', invalid_patch=patch,
                           validation_error=result['error'])
            patch = teacher_result(api, folder, 'version_patch_repair', repair_prompt,
                                   payload, validate, model, 12000)
    else:
        patch = dict(**meta, operations=[])
    dump(folder/'PATCH.json', patch)
    return apply_patch(parent['rules'], patch, meta, allowed, prefix)


def write_version(folder, name, template, rules):
    file = folder/'Skill.md'
    text = render_skill(template, rules)
    if file.is_file() and file.read_text(encoding='utf-8') != text:
        raise ValueError(f'Existing version changed: {file}')
    if not file.is_file():
        text_file(file, text)
    info = dict(name=name, sha256=sha(file), rules=rules, text=text)
    dump(folder/'VERSION.json', {k: v for k, v in info.items() if k != 'text'})
    return info
