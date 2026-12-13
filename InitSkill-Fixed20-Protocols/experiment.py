"""Produce training trajectories and run the six matched evaluation arms."""
from contextlib import nullcontext
from pathlib import Path
from shutil import copytree
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from fusion import C30, STRESS, material_change, physical_density, render, summarize_fields, validate
from initskill.methods.report07_complete_v1.actions import project
from initskill.methods.report07_complete_v1.common import MODEL, digest, dump, npz, read, sha
from initskill.methods.report07_complete_v1.engine import context
from numerics import CAP, COARSE_WEIGHT, NUMERICAL_ERRORS, PREFIX, PROTOCOL, path, prepare
from protocols import generation_prompt

FIXED_ARMS = ('coarse30', 'equal_mean')
LLM_ARMS = {'llm': (False, False), 'llm_skill': (True, False),
            'llm_fe': (False, True), 'llm_skill_fe': (True, True)}
ALL_ARMS = ('uniform', *FIXED_ARMS, *LLM_ARMS)
TRAIN_ARMS = ('coarse30', 'pg1', 'stress', 'equal_mean', 'llm', 'llm_fe')
KEYS = dict(coarse30=C30, pg1='PG1', stress=STRESS, equal_mean='mean', llm='bare')


def empty_recipe(name):
    return dict(base=name, strength='weak', regions=[], links=[], patches=[], reason='Original reference')


def equivalent(counts):
    return sum(counts.values()) - (1 - COARSE_WEIGHT)*counts.get('coarse_initialization', 0)


def choices(row, data, case, numerical=None, extended=False, reference_case=None):
    case = reference_case or case
    reference = (numerical(prepare, row, data, case, extended) if numerical else prepare(row, data, case, extended))
    reference_dir = case/'references'
    artifact = reference_dir/'fields.npz'
    if sha(artifact) != reference['sha256']:
        raise ValueError('Reference fields changed')
    with np.load(artifact, allow_pickle=False) as z:
        fields = {key:z[key] for key in z.files}
    model, _, _, _ = context(row, reference_dir, PROTOCOL, dataset_root=data)
    return reference, model, fields


def register(model, case, field, **metadata):
    key = digest(field.tolist())
    file = case/'paths'/key/'design.npz'
    if not file.is_file():
        npz(file, x=field, density=physical_density(model, field))
    return dict(design=key, density0=summarize_fields(model, {'field':field})['field'], **metadata)


def register_recipe(model, case, fields, recipe):
    if recipe is None:
        return dict(error='No valid recipe')
    try:
        field, meta = render(model, fields, recipe)
        return register(model, case, field, recipe=recipe, **meta)
    except NUMERICAL_ERRORS as exc:
        return dict(recipe=recipe, error=str(exc))


def fixed_candidates(case, reference, model, fields):
    fixed = {}
    for arm in ('coarse30','pg1','stress'):
        key = KEYS[arm]
        if key in fields:
            fixed[arm] = register(model, case, fields[key], recipe=empty_recipe(key), material_moved=0.,
                                  setup_eqfe=equivalent(reference['methods'][key]['events']))
        else:
            fixed[arm] = dict(error=f'Unavailable reference: {key}')
    anchor = next(name for name in (C30,'PG2','PG1',STRESS) if name in fields)
    fallback = register(model, case, fields[anchor], recipe=empty_recipe(anchor), material_moved=0.)
    try:
        equal = project(model, np.mean(list(fields.values()), axis=0))
        fixed['equal_mean'] = register(model, case, equal, reference_weights={name:1/len(fields) for name in fields},
                                      material_moved=material_change(model, fields[anchor], equal))
    except NUMERICAL_ERRORS as exc:
        fixed['equal_mean'] = dict(error=str(exc))
    return fixed, fallback


def trial(row, data, case, candidate, index, solve=path, probe=PREFIX):
    result = dict(candidate, index=index)
    result['prefix'] = (solve(row, data, case, result['design'], probe) if 'design' in result
                        else dict(status='unavailable', error=result.get('error')))
    return result


def reuse_first_candidate(result_file, case):
    previous = read(result_file)
    candidate = dict(next(iter(previous.get('candidates', [])),
                          dict(index=1, error='No first proposal',
                               prefix=dict(status='unavailable'))))
    if 'design' in candidate:
        source = result_file.parents[1]/'paths'/candidate['design']
        target = case/'paths'/candidate['design']
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            with TemporaryDirectory(dir=target.parent) as temporary:
                copied = Path(temporary)/'seed'
                copytree(source,copied)
                copied.replace(target)
        with np.load(target/'design.npz',allow_pickle=False) as values:
            if digest(values['x'].tolist()) != candidate['design']:
                raise ValueError('First candidate cache failed its density identity check')
    return candidate, previous.get('requests',[])[:1]


def shortlist_winner(candidates, selection_step, history_for):
    valid = [c for c in candidates if c['prefix']['status'] == 'valid']
    if not 0 <= selection_step <= PREFIX:
        raise ValueError(f'Selection step must be in [0, {PREFIX}]')

    def score(candidate):
        key = f"C{selection_step}"
        if key in candidate['prefix']:
            return candidate['prefix'][key]
        history = history_for(candidate['design'])
        if len(history) <= selection_step or history[selection_step]['step'] != selection_step:
            raise ValueError(f'Missing step {selection_step} in candidate history')
        return history[selection_step]['compliance']

    return min(valid, key=lambda c: (score(c), c['index']), default=None), len(valid)


def shortlist_losing_fe(candidates, winner):
    unique = {c['design']: c for c in candidates if 'design' in c}
    losing = sum(c['prefix'].get('total_FE', 0) for key, c in unique.items()
                 if winner is None or key != winner['design'])
    return losing, len(unique)


def observation(candidate, include_fe):
    result = dict(index=candidate['index'], recipe=candidate.get('recipe'))
    if include_fe:
        prefix = candidate['prefix']
        result['prefix'] = prefix.get('feedback', {'status':prefix['status'], 'error':prefix.get('error')})
    return result


def propose(api, case, label, generation, payload, slot, previous=(), skill=None, model=MODEL):
    inputs = dict(payload, candidate_slot=slot, previous_trials=list(previous))
    if skill is not None:
        inputs['initialization_skill'] = skill
    request = api.request_candidates(case, label, inputs, 1, generation,
                                     lambda item: validate(item, payload['reference_fields']),
                                     budget=7000, model=model)
    return request['recipes'][0], request


def measured(final, setup, losing=0):
    total = setup + losing + final.get('total_FE', 0)
    usable = [entry['compliance'] for entry in final.get('history', [])
              if entry['fe'] + setup + losing <= 501 + 1e-10]
    status = final['status']
    return dict(status=status, stop_step=final.get('stop_step'), C_cap=final.get('C500'),
                C_at_501=usable[-1] if usable and status != 'failed' else None,
                budget_converged=status == 'converged' and total <= 501 + 1e-10,
                reference_eqfe=setup, losing_FE=losing, winner_FE=final.get('total_FE', 0),
                total_eqfe=total, error=final.get('error'))


def missing(setup, message, losing=0):
    return dict(status='no_usable_candidate', error=message, stop_step=None, C_cap=None, C_at_501=None,
                budget_converged=False, reference_eqfe=setup, losing_FE=losing, winner_FE=0,
                total_eqfe=setup+losing)


def reused_outcome(old, candidate, setup):
    if (not old or candidate.get('design','')[:24] != old.get('field')
            or old.get('status') not in ('converged','censored')
            or abs(old.get('setup_eqfe', -1) - setup) > 1e-8
            or old.get('losing_prefix_eqfe',0) != 0 or old.get('C_at_501') is None):
        return None
    return dict(status=old['status'], stop_step=old['stop_step'], C_cap=old['Ccap'],
                C_at_501=old['C_at_501'], budget_converged=old['budget_converged'],
                reference_eqfe=setup, losing_FE=0, winner_FE=old['total_FE'],
                total_eqfe=setup+old['total_FE'], error=None)


def finish_training(row, data, case, name, candidate, cap, default_setup, archive=None):
    setup = candidate.get('setup_eqfe', default_setup)
    if 'design' not in candidate:
        return dict(name=name, **candidate, **{'outcome': missing(setup, candidate.get('error'))})
    prefix = candidate.get('prefix')
    if prefix is None:
        prefix = path(row, data, case, candidate['design'], PREFIX)
    old = None if cap != CAP else reused_outcome(archive, candidate, setup)
    if old is None:
        outcome = measured(path(row, data, case, candidate['design'], cap), setup)
    else:
        outcome = old
    return dict(candidate, name=name, prefix=prefix, outcome=outcome,
                terminal_source='archive_verified' if old is not None else 'local')


def train_case(row, data, out, api, prompts, cap, history):
    case = out/'train'/row['source_task_id']
    target = case/'record.json'
    if target.is_file():
        return read(target)
    try:
        reference, model, fields = choices(row, data, case)
    except NUMERICAL_ERRORS as exc:
        result = dict(case_id=row['task_key'], group_id=row['group_id'], status='reference_failed',
                      error=str(exc), trajectories=[])
        dump(target, result)
        return result
    payload = reference['payload']
    setup = equivalent(reference['FE_by_kind'])
    fixed, fallback = fixed_candidates(case, reference, model, fields)
    archive = history.get(row['source_task_id'], {})
    if archive and (archive.get('case'),archive.get('group')) != (row['task_key'],row['group_id']):
        raise ValueError(f'Archive case identity mismatch: {row["task_key"]}')
    old = archive.get('arms',{})
    old_bare = old.get('bare',{})
    prior_recipe = old_bare.get('recipe') if old_bare.get('api',{}).get('status') == 'ok' else None
    try:
        bare = validate(prior_recipe, fields) if prior_recipe is not None else None
    except (TypeError,ValueError):
        bare = None
    if bare is None:
        bare, request2 = propose(api, case, 'bare', prompts['generate'], payload, 2)
    else:
        request2 = {'status':'archive_recipe'}
    candidate1 = trial(row,data,case,fallback,1)
    candidate2 = trial(row,data,case,register_recipe(model,case,fields,bare),2)
    observed = [observation(c,True) for c in (candidate1,candidate2)]
    requests = {'llm':request2}
    revision, requests['llm_fe'] = propose(api,case,'revision',prompts['generate'],payload,3,observed)
    candidate3 = register_recipe(model,case,fields,revision)
    records = []
    for name in TRAIN_ARMS:
        candidate = (fixed[name] if name in fixed else
                     candidate2 if name == 'llm' else candidate3)
        if name == 'coarse30' and fixed[name].get('design') == candidate1.get('design'):
            candidate = dict(candidate, prefix=candidate1['prefix'])
        if name == 'llm_fe':
            candidate['seen_before_generation'] = observed if 'llm_fe' in requests else []
        records.append(finish_training(row,data,case,name,candidate,cap,setup,old.get(KEYS.get(name,''))))
    alternate = old.get('bare_alt',{})
    if cap == CAP and alternate.get('api',{}).get('status') == 'ok':
        try:
            alternate_recipe = validate(alternate['recipe'],fields)
            alt = register_recipe(model,case,fields,alternate_recipe)
        except (KeyError,TypeError,ValueError):
            alt = {}
        outcome = reused_outcome(alternate,alt,setup)
        if outcome is not None:
            records.append(dict(alt,name='llm_alt_archive',outcome=outcome,
                                terminal_source='archive_verified'))
    result = dict(case_id=row['task_key'],group_id=row['group_id'],status='complete',cap=cap,
                  **payload,coordinate_convention='normalized x,y; origin bottom left; rows bottom to top',
                  anchor_reference=fallback['recipe']['base'],trajectories=records,requests=requests)
    dump(target,result)
    return result


def evaluate_uniform(row, data, case, cap):
    model, _, _, _ = context(row, case/'uniform_setup', PROTOCOL, dataset_root=data)
    candidate = register(model, case, model.initial(), recipe=empty_recipe('uniform'))
    outcome = measured(path(row, data, case, candidate['design'], cap), 0.)
    return dict(outcome, case=row['task_key'], arm='uniform', cap=cap, candidates=[candidate])


def evaluate_case(row, data, out, api, prompts, cap, arms, skill=None, *,
                  variants=None, case=None, numerical=None, model_id=MODEL, selection_step=PREFIX,
                  policy=None, extended=False, reference_case=None, seed_result=None,
                  skill_slots=None, reference_lock=None):
    case = case or out/'cases'/row['source_task_id']
    variants = variants or {}
    results = [case/arm/'result.json' for arm in arms]
    if all(f.is_file() for f in results):
        return [read(f) for f in results]
    def solve(*args):
        return numerical(path, *args) if numerical else path(*args)

    if 'uniform' in arms:
        file = case/'uniform'/'result.json'
        if not file.is_file():
            try:
                args = (row, data, case, cap)
                result = numerical(evaluate_uniform, *args) if numerical else evaluate_uniform(*args)
            except NUMERICAL_ERRORS as exc:
                result = dict(missing(0., str(exc)), case=row['task_key'], arm='uniform', cap=cap)
            dump(file, result)
        if all(f.is_file() for f in results):
            return [read(f) for f in results]
    try:
        with reference_lock if reference_lock is not None else nullcontext():
            reference, model, fields = choices(row,data,case,numerical,extended,reference_case)
    except NUMERICAL_ERRORS as exc:
        for arm,f in zip(arms,results):
            if not f.is_file():
                dump(f,dict(missing(0.,str(exc)),case=row['task_key'],arm=arm,status='reference_failed'))
        return [read(f) for f in results]
    if extended and any(arm in FIXED_ARMS for arm in arms):
        raise ValueError('Run the fixed baselines through the common three-reference menu')
    fixed = fixed_candidates(case,reference,model,fields)[0] if any(a in FIXED_ARMS for a in arms) else {}
    setup = equivalent(reference['FE_by_kind'])
    for arm,file in zip(arms,results):
        if file.is_file():
            continue
        started = perf_counter()
        info = dict(arm=arm,case=row['task_key'],cap=cap)
        if arm in FIXED_ARMS:
            candidate = fixed[arm]
            fee = candidate.get('setup_eqfe', setup)
            score = (measured(solve(row,data,case,candidate['design'],cap),fee)
                     if 'design' in candidate else missing(fee,candidate.get('error')))
            info['candidates'] = [candidate]
        elif policy is not None:
            use_skill, include_fe = LLM_ARMS['llm_skill_fe' if arm in variants else arm]
            instruction = variants.get(arm, skill) if use_skill else None
            candidates, requests = [], []
            prompt = generation_prompt(prompts['generate'], policy)

            def generate(label, count, slot, previous):
                inputs = dict(reference['payload'], candidate_slot=slot, candidate_count=count,
                              previous_trials=previous)
                inputs['feedback_visible'] = bool(policy.feedback and include_fe)
                if instruction and (skill_slots is None or slot in skill_slots):
                    inputs['initialization_skill'] = instruction
                response = api.request_candidates(case, label, inputs, count, prompt,
                    lambda item: validate(item, inputs['reference_fields']), budget=7000, model=model_id)
                requests.append({k:v for k,v in response.items() if k != 'recipes'})
                return response['recipes']

            def register_trial(recipe, slot):
                entry = dict(register_recipe(model, case, fields, recipe), index=slot)
                return trial(row, data, case, entry, slot, solve, policy.probe) if policy.probe is not None else entry

            if policy.sequential:
                for slot in range(1, policy.count+1):
                    observed = [observation(entry, include_fe) for entry in candidates]
                    if slot == 1 and seed_result is not None:
                        candidate, first_request = reuse_first_candidate(seed_result,case)
                        requests.extend(first_request)
                    else:
                        recipe, = generate(f'{arm}/candidate{slot}', 1, slot, observed)
                        candidate = register_trial(recipe, slot)
                    candidates.append(dict(candidate, observed=observed))
            else:
                recipes = generate(f'{arm}/batch', policy.count, 1, [])
                candidates.extend(register_trial(recipe, slot) for slot,recipe in enumerate(recipes, 1))

            if policy.probe is None:
                winner = next((entry for entry in candidates if 'design' in entry), None)
                valid_count = int(winner is not None)
                losing, distinct = 0, valid_count
            else:
                def history_for(design):
                    return read(case/'paths'/design/'checkpoint.json')['history']
                winner, valid_count = shortlist_winner(candidates, selection_step, history_for)
                losing, distinct = shortlist_losing_fe(candidates, winner)
            score = (measured(solve(row,data,case,winner['design'],cap),setup,losing) if winner
                     else missing(setup,'No usable candidate',losing))
            info.update(candidates=candidates, distinct_layouts=distinct, valid_prefixes=valid_count,
                        selection_step=(selection_step if policy.probe is not None else None),
                        winner=winner['index'] if winner else None, requests=requests)
        else:
            use_skill, include_fe = LLM_ARMS['llm_skill_fe' if arm in variants else arm]
            instruction = variants.get(arm,skill) if use_skill else None
            candidates, requests, labels = [], [], []
            for slot in (1, 2, 3):
                label = f'{arm}/candidate{slot}'
                previous = [observation(c, include_fe) for c in candidates]
                recipe, request = propose(api, case, label, prompts['generate'],
                                          reference['payload'], slot, previous, instruction, model_id)
                candidate = register_recipe(model, case, fields, recipe)
                candidates.append(trial(row, data, case, candidate, slot, solve))
                requests.append({k: v for k, v in request.items() if k != 'recipes'})
                labels.append(label)
            def history_for(design):
                return read(case/'paths'/design/'checkpoint.json')['history']

            winner, valid_count = shortlist_winner(candidates, selection_step, history_for)
            losing, distinct = shortlist_losing_fe(candidates, winner)
            score = (measured(solve(row,data,case,winner['design'],cap), setup, losing) if winner
                     else missing(setup,'No valid 30-step candidate',losing))
            info.update(candidates=candidates, distinct_layouts=distinct, valid_prefixes=valid_count,
                        selection_step=selection_step,
                        winner=winner['index'] if winner else None,
                        request_labels=labels, requests=requests)
        dump(file,dict(info,**score,wall_seconds=perf_counter()-started))
    return [read(f) for f in results]


def metrics(records):
    return dict(cases=len(records),converged=sum(r['status']=='converged' for r in records),
                budget_converged=sum(r['budget_converged'] for r in records),
                valid=sum(r['C_at_501'] is not None for r in records),
                no_candidate=sum(r['status'] in ('no_usable_candidate','reference_failed') for r in records),
                mean_eqfe=mean(r['total_eqfe'] for r in records),
                requests=sum(len(r.get('requests',[])) for r in records),
                api_attempts=sum(q['attempts'] for r in records for q in r.get('requests',[])),
                wall_seconds=sum(r.get('wall_seconds',0.) for r in records))
