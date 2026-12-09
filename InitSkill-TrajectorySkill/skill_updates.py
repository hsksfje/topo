"""Create evidence summaries and apply auditable updates to the Skill rules."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from random import Random
from zipfile import ZipFile
import json
import re

from distill import SLOTS, render_skill, teacher_result, text_file
from initskill.methods.report07_complete_v1.common import dump, sha

SECTIONS = dict(zip(('reference_selection', 'layout_editing', 'feedback_revision'), SLOTS))
ARCHIVED_ARMS = ('PG1', 'COARSE30_MPC', 'STRESS_TRAJ_B025', 'mean', 'bare', 'bare_alt')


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
                               trajectories=arms, observed_feedback=False))
    return output


def compact_result(record):
    candidates = []
    for c in record.get('candidates', []):
        prefix = c.get('prefix', {})
        fe = prefix.get('feedback') or {}
        fields = ('strain_energy_share30', 'compliance_sensitivity_share30')
        hot = set()
        for field in fields:
            grid = fe.get(field, [])
            ranked = sorted(((v, x, y) for y, line in enumerate(grid) for x, v in enumerate(line)),
                            reverse=True)
            hot.update((x, y) for _, x, y in ranked[:2])
        spatial = [dict(x=x, y=y, density0=c['density0'][y][x],
                        density30=fe['density30'][y][x], energy=fe[fields[0]][y][x],
                        sensitivity=fe[fields[1]][y][x]) for x, y in sorted(hot)]
        candidates.append(dict(index=c['index'], recipe=c.get('recipe'),
                               material_moved=c.get('material_moved'),
                               prefix_status=prefix.get('status'),
                               C={k: fe[k] for k in ('C0', 'C10', 'C20', 'C30') if k in fe},
                               spatial_cells_8x8=spatial))
    return dict(winner=record.get('winner'), candidates=candidates,
                C_at_501=record['C_at_501'], status=record['status'],
                total_eqfe=record['total_eqfe'], budget_converged=record['budget_converged'],
                request_status=[r['status'] for r in record.get('requests', [])])


def live_evidence(rows, history, bare, current, previous=None):
    for row in rows:
        case_id = row['task_key']
        seed = history[case_id]
        record = current[case_id]
        pair = dict(case_id=case_id, features=seed['features'], loads=seed['loads'],
                    supports=seed['supports'], baseline=compact_result(bare[case_id]),
                    current=compact_result(record))
        if previous:
            pair['parent'] = compact_result(previous[case_id])
        rollout = pair['current']
        valid_prefix_slots = {c['index'] for c in rollout['candidates'] if 'C30' in c['C']}
        pair['observed_feedback'] = (
            record['C_at_501'] is not None
            and bare[case_id]['C_at_501'] is not None
            and any(status == 'ok' and any(prior < slot for prior in valid_prefix_slots)
                    for slot, status in enumerate(rollout['request_status'], 1))
        )
        yield pair


def evidence_ids(evidence):
    ids = {item['case_id'] for item in evidence}
    return {key: ({item['case_id'] for item in evidence if item['observed_feedback']}
                  if key == 'feedback_revision' else ids) for key in SECTIONS}


def summaries(api, folder, prompt, model, phase, evidence, workers):
    batch_size = 20 if phase == 'P0' else 10

    def work(start):
        batch = evidence[start:start + batch_size]
        allowed = evidence_ids(batch)

        def validate(item):
            lessons = item['lessons']
            if not isinstance(lessons, list):
                raise ValueError('Expected a lessons list')
            for lesson in lessons:
                if set(lesson) != {'section', 'text', 'support_ids', 'counterexample_ids'}:
                    raise ValueError('Unexpected lesson fields')
                section = lesson['section']
                if section not in allowed or not isinstance(lesson['text'], str) or not lesson['text'].strip():
                    raise ValueError('Invalid lesson')
                for key in ('support_ids', 'counterexample_ids'):
                    ids = lesson[key]
                    if not isinstance(ids, list) or any(i not in allowed[section] for i in ids):
                        raise ValueError('Lesson cites an unavailable case')
                if not lesson['support_ids']:
                    raise ValueError('Lesson needs supporting cases')
            return lessons

        return teacher_result(api, folder, f'lessons_{start // batch_size:03d}',
                              prompt, dict(phase=phase, paired_rollouts=batch,
                                           eligible_case_ids={k: sorted(v) for k, v in allowed.items()}),
                              validate, model, 7000)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        output = [lesson for batch in pool.map(work, range(0, len(evidence), batch_size)) for lesson in batch]
    dump(folder/'LESSONS.json', output)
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
            keys.add('text')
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
        text = op['text']
        if (not isinstance(text, str) or not text.strip()
                or any(mark in text for mark in ('\n', '\r', '{{', '```'))):
            raise ValueError('Expected one plain-text rule')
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


def propose(api, folder, prompt, model, phase, name, parent, lessons, evidence, rejections):
    allowed = evidence_ids(evidence)
    meta = dict(round=phase, parent_version=parent['name'], parent_sha256=parent['sha256'])
    prefix = name + '-'
    payload = dict(**meta, new_rule_id_prefix=prefix, current_skill=parent['text'],
                   current_rules={k: parent['rules'][v] for k, v in SECTIONS.items()},
                   candidate_rules=lessons, rejected_changes=rejections,
                   eligible_case_ids={k: sorted(v) for k, v in allowed.items()})

    def validate(patch):
        apply_patch(parent['rules'], patch, meta, allowed, prefix)
        return patch

    if lessons:
        patch = teacher_result(api, folder, 'version_patch', prompt, payload, validate, model, 12000)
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
