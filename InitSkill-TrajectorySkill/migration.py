"""Import compatible, paid baseline artifacts from the schema-3 experiment."""
from shutil import copy2, copytree
import json
import re

import numpy as np

from dataset import KEYS
from distill import SLOTS, render_skill
from experiment import observation
from initskill.methods.report07_complete_v1.common import digest, dump, read, sha
from initskill.physics import SolverConfig
from skill_updates import apply_patch, evidence_ids, validate_lessons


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


def old_version(source, evidence, template):
    folder = source/'versions'/'p0_1'
    if not (folder/'VERSION.json').is_file():
        return None
    info = read(folder/'VERSION.json')
    rules = info['rules']
    skill = render_skill(template, rules)
    if (info['name'] != 'p0_1' or folder.joinpath('Skill.md').read_text(encoding='utf-8') != skill
            or sha(folder/'Skill.md') != info['sha256']):
        raise ValueError('Legacy P0 Skill cannot be reproduced')
    s0 = source/'versions'/'s0'/'Skill.md'
    if s0.read_text(encoding='utf-8') != render_skill(template, {key: [] for key in SLOTS}):
        raise ValueError('Legacy template differs')
    patch = read(folder/'PATCH.json')
    parent = {section: [] for section in SLOTS}
    metadata = dict(round='P0', parent_version='s0', parent_sha256=sha(s0))
    if apply_patch(parent, patch, metadata, evidence_ids(evidence), 'p0_1-') != rules:
        raise ValueError('Legacy P0 rules do not match the recorded patch')
    return skill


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


def import_previous(source, out, rows, config, history, prompts):
    file = out/'MIGRATION.json'
    if file.is_file():
        saved = read(file)
        if saved['source'] != str(source):
            raise ValueError('Destination is already linked to another legacy run')
        return saved
    old = read(source/'RUN.json')
    if old.get('schema') != 3 or old.get('fixture') or any(old.get(k) != config[k] for k in
            ('bundle', 'cap', 'model', 'teacher_model', 'language', 'seed', 'protocol')):
        raise ValueError('Legacy run is not compatible with this data, model, or numerical protocol')
    s0 = render_skill(prompts['template'], {key: [] for key in SLOTS})
    if (source/'versions/s0/Skill.md').read_text(encoding='utf-8') != s0:
        raise ValueError('Legacy S0 text differs')
    evidence = list(history.values())
    skills = {'llm_fe': None, 's0': s0}
    skipped = {}
    try:
        prior_candidate = old_version(source, evidence, prompts['template'])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        prior_candidate = None
        skipped['legacy p0_1 version'] = str(exc)
    if prior_candidate is not None:
        skills['p0_1'] = prior_candidate
        for name in ('Skill.md', 'VERSION.json', 'PATCH.json'):
            copy_artifact(source/'versions/p0_1'/name, out/'versions/p0_1'/name)
        previous_decision = source/'versions/p0_1/requests/version_patch'
        if previous_decision.exists():
            copytree(previous_decision, out/'legacy/p0_1/version_patch', dirs_exist_ok=True)

    archived = source/'evidence/P0'
    lessons_count = 0
    if (archived/'LESSONS.json').is_file() and (archived/'PAIRED.json').is_file():
        old_evidence = read(archived/'PAIRED.json')
        projected = [dict(case, trajectories={k: v for k, v in case['trajectories'].items() if k != 'U'})
                     for case in evidence]
        if digest(old_evidence) == digest(projected):
            lessons = validate_lessons(read(archived/'LESSONS.json'), evidence_ids(evidence))
            lessons_count = len(lessons)
            copy_artifact(archived/'LESSONS.json', out/'legacy/P0/LESSONS.json')
            if (archived/'requests').is_dir():
                copytree(archived/'requests', out/'legacy/P0/requests', dirs_exist_ok=True)

    counts = {name: 0 for name in skills}
    numerical_paths = 0
    for row in rows:
        case = row['source_task_id']
        src = source/'valid/cases'/case
        dst = out/'valid/cases'/case
        identity = case_identity(row, config['protocol'])
        try:
            reference = read(src/'references/reference.json')
            if (read(src/'references/task_identity.json') != identity or
                    sha(src/'references/fields.npz') != reference['sha256'] or
                    sha(dst/'references/fields.npz') != reference['sha256'] or
                    read(dst/'references/reference.json')['payload'] != reference['payload']):
                raise ValueError('Reference identity or payload differs')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            skipped[case] = str(exc)
            continue
        for arm, skill in skills.items():
            try:
                candidates = validate_rollout(src, arm, row, config, prompts['generate'], skill, reference)
                numerical_paths += paths_for(src, dst, candidates, identity)
                copytree(src/'requests'/arm, dst/'requests'/arm, dirs_exist_ok=True)
                copy_artifact(src/arm/'result.json', dst/arm/'result.json')
                counts[arm] += 1
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                skipped[f'{case}/{arm}'] = str(exc)
    result = dict(source=str(source), valid_rollouts=counts, numerical_paths=numerical_paths,
                  p0_first_candidate=prior_candidate is not None, legacy_lessons=lessons_count,
                  skipped=skipped)
    dump(file, result)
    return result
