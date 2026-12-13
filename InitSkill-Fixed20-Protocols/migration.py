"""Reuse baseline results whose prompts and physics remain compatible."""
from shutil import copy2, copytree
import json
import re

import numpy as np

from dataset import KEYS
from distill import SLOTS, render_skill
from experiment import measured, observation
from initskill.methods.report07_complete_v1.common import digest, dump, read, sha
from initskill.physics import SolverConfig


def copy_artifact(source, target):
    if target.exists():
        if sha(source) != sha(target):
            raise ValueError(f'Existing destination artifact differs: {target}')
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + '.import')
    copy2(source, temporary)
    temporary.replace(target)


def case_identity(row, protocol):
    return dict(task_key=row['task_key'], assets={k: row['assets'][k]['sha256'] for k in KEYS},
                solver=vars(SolverConfig(rmin=2.5*row['nx']/64)), protocol=protocol)


def source_request(case, arm, slot, prompt, model, expected):
    branch = case/'requests'/arm/f'candidate{slot}'
    request = read(branch/'request.json')
    contract = dict(model=model, thinking={'type': 'enabled'}, reasoning_effort='low',
                    temperature=.2, response_format={'type': 'json_object'})
    if any(request.get(k) != v for k, v in contract.items()):
        raise ValueError('Model request contract changed')
    messages = request['messages']
    if (len(messages) != 2 or messages[0] != dict(role='system', content=prompt)
            or messages[1]['role'] != 'user' or json.loads(messages[1]['content']) != expected):
        raise ValueError('Generation inputs changed')
    decision = read(branch/'decision.json')
    if decision['identity'] != digest(request):
        raise ValueError('Legacy request hash mismatch')
    return decision


def validate_rollout(source, arm, row, config, prompt, skill, reference):
    outcome = read(source/arm/'result.json')
    candidates = outcome['candidates']
    if ((outcome['case'], outcome['arm'], outcome.get('cap')) !=
            (row['task_key'], arm, config['cap']) or [c['index'] for c in candidates] != [1, 2, 3]):
        raise ValueError('Legacy result identity or three-candidate protocol differs')
    for slot, candidate in enumerate(candidates, 1):
        payload = dict(reference['payload'], candidate_slot=slot,
                       previous_trials=[observation(c, True) for c in candidates[:slot-1]])
        if skill is not None:
            payload['initialization_skill'] = skill
        decision = source_request(source, arm, slot, prompt, config['model'], payload)
        if (decision['recipes'] != [candidate.get('recipe')]
                or {k: v for k, v in decision.items() if k != 'recipes'} != outcome['requests'][slot-1]):
            raise ValueError('Legacy recorded recipe or receipts differ')
    return candidates


def paths_for(source, target, candidates, identity):
    count = 0
    for design in {c['design'] for c in candidates if 'design' in c}:
        folder = source/'paths'/design
        if not re.fullmatch(r'[a-f0-9]{64}', design) or read(folder/'task_identity.json') != identity:
            raise ValueError('Legacy numerical path identity changed')
        with np.load(folder/'design.npz', allow_pickle=False) as fields:
            if digest(fields['x'].tolist()) != design:
                raise ValueError('Legacy density fingerprint changed')
        new = target/'paths'/design
        if not new.exists():
            copytree(folder, new, dirs_exist_ok=True)
            count += 1
    return count


def validate_uniform(source, row, identity, cap):
    result = read(source/'uniform/result.json')
    if (result['case'], result['arm'], result.get('cap')) != (row['task_key'], 'uniform', cap):
        raise ValueError('Uniform result identity changed')
    candidate, = result['candidates']
    design = candidate['design']
    if not re.fullmatch(r'[a-f0-9]{64}', design):
        raise ValueError('Invalid Uniform design fingerprint')
    folder = source/'paths'/design
    if read(folder/'task_identity.json') != identity:
        raise ValueError('Uniform solver or physical inputs changed')
    with np.load(folder/'design.npz', allow_pickle=False) as fields:
        if not np.all(fields['x'] == row['volume_fraction']):
            raise ValueError('Legacy Uniform density is not uniform at the target volume')
    rebuilt = measured(read(folder/f'final_{cap}.json'), 0.)
    if any(rebuilt[key] != result[key] for key in rebuilt):
        raise ValueError('Legacy Uniform outcome disagrees with the stored numerical path')
    return [candidate]


def import_previous(source, out, rows, config, prompts, panel=()):
    file = out/'MIGRATION.json'
    if file.is_file():
        saved = read(file)
        if saved['source'] != str(source):
            raise ValueError('Destination is already linked to another legacy run')
        return saved
    old = read(source/'RUN.json')
    if old.get('schema') not in (3, 4, 5, 6) or old.get('fixture') or any(old.get(k) != config[k] for k in
            ('bundle', 'cap', 'protocol')):
        raise ValueError('Legacy run is not compatible with this data or numerical protocol')
    old_s0 = source/'versions/s0/Skill.md'
    skill = render_skill(prompts['template'], {key: [] for key in SLOTS})
    reuse_s0 = (old.get('schema') in (5, 6) and old_s0.is_file()
                and old_s0.read_text(encoding='utf-8') == skill)
    counts = {'valid': {'uniform': 0, 'llm_fe': 0}}
    if reuse_s0:
        counts['valid']['s0'] = 0
    if old.get('schema') in (5, 6):
        counts['train'] = {'llm_fe': 0}
        if reuse_s0:
            counts['train']['s0'] = 0
    cases = [('valid', row) for row in rows]
    if 'train' in counts:
        cases.extend(('train', row) for row in panel)
    numerical_paths = 0
    skipped = {}
    for split, row in cases:
        case = row['source_task_id']
        src = source/split/'cases'/case
        dst = out/split/'cases'/case
        identity = case_identity(row, config['protocol'])
        for arm in counts[split]:
            try:
                if arm == 'uniform':
                    candidates = validate_uniform(src, row, identity, config['cap'])
                else:
                    if old.get('selection_step', 30) != config.get('selection_step', 30):
                        raise ValueError('The source uses different winner selection; use reselect_return.py to replay it')
                    if old['model'] != config['model'] or old['language'] != config['language']:
                        raise ValueError('Bare model or language differs')
                    reference = read(src/'references/reference.json')
                    if (read(src/'references/task_identity.json') != identity or
                            sha(src/'references/fields.npz') != reference['sha256'] or
                            sha(dst/'references/fields.npz') != reference['sha256'] or
                            read(dst/'references/reference.json')['payload'] != reference['payload']):
                        raise ValueError('Reference identity or payload differs')
                    candidates = validate_rollout(src, arm, row, config, prompts['generate'], skill if arm == 's0' else None, reference)
                numerical_paths += paths_for(src, dst, candidates, identity)
                if arm != 'uniform':
                    copytree(src/'requests'/arm, dst/'requests'/arm, dirs_exist_ok=True)
                copy_artifact(src/arm/'result.json', dst/arm/'result.json')
                counts[split][arm] += 1
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                skipped[f'{split}/{case}/{arm}'] = str(exc)
    old_audit = source/'train/baselines/LOSER_AUDIT.json'
    if (panel and old_audit.is_file()
            and all(counts.get('train', {}).get(arm) == len(panel) for arm in ('llm_fe', 's0'))):
        copy_artifact(old_audit, out/'train/baselines/LOSER_AUDIT.json')
    result = dict(source=str(source), source_schema=old['schema'], source_teacher_model=old['teacher_model'],
                  valid_rollouts=counts['valid'],
                  train_rollouts=counts.get('train', {}), numerical_paths=numerical_paths,
                  skipped=skipped)
    dump(file, result)
    return result
