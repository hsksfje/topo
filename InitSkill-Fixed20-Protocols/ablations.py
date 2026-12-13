"""Development-side distillation controls and the winner's native ID300 controls."""
from concurrent.futures import ThreadPoolExecutor
from csv import DictWriter
from statistics import mean

from capped import score, steps, terminal
from experiment import measured, missing, shortlist_winner
from numerics import path
from run import SLOTS, bind
from initskill.methods.report07_complete_v1.common import dump, read, sha


def save_table(folder, table, details=None):
    folder.mkdir(parents=True, exist_ok=True)
    dump(folder/'SUMMARY.json', dict(arms=table, **(details or {})))
    columns = ['arm', *next(iter(table.values()))]
    tmp = folder/'results.csv.part'
    with tmp.open('w',encoding='utf-8-sig',newline='') as file:
        writer=DictWriter(file,fieldnames=columns)
        writer.writeheader()
        writer.writerows({'arm': name,**values} for name,values in table.items())
    tmp.replace(folder/'results.csv')


def comparison(treatment, control, uniform, cap):
    groups = [{row['case']: row for row in records} for records in (treatment, control, uniform)]
    a, b, u = groups
    if not a or a.keys() != b.keys() or a.keys() != u.keys():
        raise ValueError('Ablation comparison requires the same cases in all three arms')
    common = [(a[key], b[key]) for key in a if all(
        group[key]['status'] == 'converged' and terminal(group[key]) is not None for group in groups)]
    return dict(mean_paired_delta_T=mean(steps(a[key], cap)-steps(b[key], cap) for key in a),
                triple_converged_pairs=len(common),
                final_compliance_vs_control_pct=(
                    100*mean(terminal(x)/terminal(y)-1 for x,y in common) if common else None))


def paired_table(folder, arms, uniform, cap, contrasts, **details):
    table = {name:score(rows, uniform, cap) for name,rows in arms.items()}
    paired = {label:dict(treatment=a, control=b, **comparison(arms[a],arms[b],uniform,cap))
              for label,(a,b) in contrasts.items()}
    table['uniform'] = score(uniform,uniform,cap)
    for label, values in table.items():
        control = next((effect for effect in paired.values() if effect['treatment']==label), None)
        values.update(paired_control=control['control'] if control else None,
                      mean_delta_T_vs_control=control['mean_paired_delta_T'] if control else None,
                      triple_converged_pairs=control['triple_converged_pairs'] if control else None,
                      final_compliance_vs_control_pct=control['final_compliance_vs_control_pct'] if control else None)
    save_table(folder, table, dict(comparisons=paired, **details))
    if paired:
        records = [dict(contrast=label, **value) for label,value in paired.items()]
        temp = folder/'comparisons.csv.part'
        with temp.open('w',encoding='utf-8-sig',newline='') as stream:
            writer = DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        temp.replace(folder/'comparisons.csv')


def audit_branch(flow, uniform, *, p0_only=False):
    attempts = {}
    for folder in sorted((flow.out/'versions').iterdir()):
        if not folder.is_dir() or folder.name == 's0' or (p0_only and not folder.name.startswith('p0_')):
            continue
        item = {}
        if (folder/'GATE.json').is_file():
            item['gate'] = read(folder/'GATE.json')
        for marker in ('NO_CHANGE', 'DUPLICATE'):
            if (folder/f'{marker}.json').is_file():
                item[marker.lower()] = read(folder/f'{marker}.json')
        if (folder/'train'/'SUMMARY.json').is_file() and not p0_only:
            item['train_metrics'] = read(folder/'train'/'SUMMARY.json')['arms']
        if (folder/'PATCH.json').is_file():
            patch = read(folder/'PATCH.json')
            item.update(parent=patch['parent_version'], operations=len(patch['operations']))
        attempts[folder.name] = item

    folders = ([flow.out/'evidence'/'P0', *(p for p in (flow.out/'versions').iterdir()
                                           if p.name.startswith('p0_'))] if p0_only else
               [flow.out/'evidence',flow.out/'versions'])
    receipts = [read(file) for folder in folders for file in folder.rglob('decision.json')]
    evidence = flow.out/'evidence'/'P0'
    counts = {name:(len(read(evidence/name/'PAIRED.json')) if (evidence/name/'PAIRED.json').is_file() else 0)
              for name in ('history','closed_loop')}
    first = next((name for name,item in attempts.items() if name.startswith('p0_') and 'gate' in item),None)
    return dict(attempts=attempts, first_scored_p0=first, evidence_cases=counts,
                teacher=dict(logical_requests=len(receipts), **{
                    key:sum(value.get(key,0) for value in receipts)
                    for key in ('attempts','billed_attempts','input_tokens','output_tokens')}),
                p0=read(flow.out/'INITIAL.json')['selected'],
                uniform=score(uniform,uniform,flow.config['cap']))


def development(root, factory, code):
    out = root/'ablation'/'development'
    full = factory('F1','P1')
    bind(out/'ANALYSIS.json', dict(code=code, protocol='P1', menu='F1'))
    _, frozen = full.freeze()
    valid = full.valid
    cap = full.config['cap']
    uniform = full.rollout('valid',valid,('uniform',))

    def version_rows(flow, name):
        file = flow.out/'versions'/name/'Skill.md'
        variant = dict(name=name, text=file.read_text(encoding='utf-8'))
        return flow.rollout('valid',valid,(name,),variant)

    arms = {'s0':version_rows(full,'s0')}
    contrasts = {}
    branches = {}
    statuses = {}
    for label, flow in (
        ('full',full),
        ('no_fixed20',factory('F1','P1',fixed20=False,rounds=0,suffix='no_fixed20')),
        ('no_closed_loop',factory('F1','P1',closed_loop=False,rounds=0,suffix='no_closed_loop')),
    ):
        if label != 'full':
            flow.freeze()
        audit = audit_branch(flow,uniform)
        branches[label] = audit
        first = audit['first_scored_p0']
        selected = audit['p0']
        if first:
            arms[f'{label}_first_p0'] = version_rows(flow,first)
            control = 's0' if label == 'full' else 'full_first_p0'
            if control in arms:
                contrasts[f'{label}_first_legal_p0'] = (f'{label}_first_p0',control)
        if selected:
            arms[f'{label}_accepted_p0'] = (arms[f'{label}_first_p0'] if selected==first else
                                             version_rows(flow,selected))
        statuses[label] = dict(first_scored=first, accepted=selected,
                               first_failed_checks=[
                                   key for key,passed in audit['attempts'][first]['gate']['checks'].items()
                                   if not passed] if first else [])
    if 'full_accepted_p0' in arms:
        contrasts['T1_distilled_rules'] = ('full_accepted_p0','s0')
        for contrast,label in (('T2_fixed20','no_fixed20'),('T3_closed_loop','no_closed_loop')):
            if f'{label}_accepted_p0' in arms:
                contrasts[contrast] = ('full_accepted_p0',f'{label}_accepted_p0')
        final = frozen['version']
        p0 = branches['full']['p0']
        same = sha(full.out/'versions'/p0/'Skill.md') == frozen['skill_sha256']
        arms['final'] = arms['full_accepted_p0'] if same else version_rows(full,final)
        contrasts['T4_multiround'] = ('final','full_accepted_p0')
        statuses['T4'] = 'no_accepted_update' if same else 'updated'
    else:
        statuses['T4'] = 'no_accepted_full_p0'
    statuses['T2'] = ('compared' if 'T2_fixed20' in contrasts else 'missing_accepted_p0')
    statuses['T3'] = ('compared' if 'T3_closed_loop' in contrasts else 'missing_accepted_p0')
    paired_table(out/'distillation',arms,uniform,cap,contrasts,
                 status=statuses, branches=branches, full_p0_cost=audit_branch(full,uniform,p0_only=True))

    name = frozen['version']
    variant = dict(name=name,text=(full.out/'skill'/'Skill.md').read_text(encoding='utf-8'))
    full_results = version_rows(full,name)
    bare = full.rollout('valid',valid,('llm_fe',))
    stages = {}
    for label, slots, seed_dir, seed_arm in (
        ('initial_only',(1,), full.baseline_root('s0',variant['text'])/'valid' if name=='s0'
         else full.out/'valid', name),
        ('feedback_only',(2,3),full.baseline_root('llm_fe')/'valid','llm_fe'),
    ):
        stages[label] = full.rollout(f'ablation_dev_{label}',valid,(name,),variant,
                                    reference_stage='valid', skill_slots=slots,
                                    seed_stage=seed_dir, seed_arm=seed_arm)
    paired_table(out/'skill_placement',dict(full=full_results,bare=bare,**stages),uniform,cap,
                 dict(T5_feedback_given_initial=('full','initial_only'),
                      T5_initial_given_feedback=('full','feedback_only'),
                      T5_initial_only_vs_bare=('initial_only','bare'),
                      T5_feedback_only_vs_bare=('feedback_only','bare')),
                 skill_version=name, skill_sha256=frozen['skill_sha256'],
                 shared_first=dict(initial_only='full',feedback_only='bare'))


def id300(root, flow, test, meta, skill, code, *, first=True, second=True):
    out = root/'ablation'/'id300'
    tag = f"{flow.config['menu']}-{flow.config['policy']}"
    cap = flow.config['cap']
    bind(out/'ANALYSIS.json', dict(code=code,winner=tag,skill_sha256=meta['skill_sha256']))
    uniform = flow.rollout('id300',test,('uniform',))
    original = flow.rollout('id300',test,('llm_skill_fe',),skill)
    if first:
        bare = flow.rollout('ablation_id_native',test,('llm_fe',),reference_stage='id300')
        arms = dict(frozen=original,bare=bare)
        contrasts = dict(I1_skill=('frozen','bare'))
        if meta['version'] != 's0':
            s0 = flow.version('s0',{slot:[] for slot in SLOTS})
            arms['s0'] = flow.rollout('ablation_id_native',test,('s0',),s0,reference_stage='id300')
            contrasts['I1_rules'] = ('frozen','s0')
        interaction = None
        if flow.policy.feedback:
            for label, arm, variant, seed_stage, seed_arm in (
                ('hidden_bare','llm',None,'ablation_id_native','llm_fe'),
                ('hidden_frozen','llm_skill',skill,'id300','llm_skill_fe'),
            ):
                arms[label] = flow.rollout('ablation_id_hidden',test,(arm,),variant,
                                           reference_stage='id300',seed_stage=flow.out/seed_stage,
                                           seed_arm=seed_arm)
            contrasts.update(I2_FE_with_skill=('frozen','hidden_frozen'),
                             I2_FE_without_skill=('bare','hidden_bare'),
                             I2_skill_without_FE=('hidden_frozen','hidden_bare'))
            deltas = [comparison(arms[a],arms[b],uniform,cap)['mean_paired_delta_T']
                      for a,b in (contrasts['I2_FE_with_skill'],contrasts['I2_FE_without_skill'])]
            interaction = deltas[0]-deltas[1]
        paired_table(out/'first',arms,uniform,cap,contrasts,winner=tag,
                     I1_rules='compared' if meta['version']!='s0' else 'winner_is_s0',
                     I2='compared' if flow.policy.feedback else 'not_applicable',
                     feedback_interaction_delta_T=interaction)

    if second:
        if not (out/'first'/'SUMMARY.json').is_file():
            raise ValueError('Run ablate-id300-first before ablate-id300-second')
        if flow.policy.count > 1:
            pool_diagnostics(flow,test,original,uniform,out/'pool')
        else:
            dump(out/'pool_status.json',dict(I3='not_applicable',I4='not_applicable',reason='single proposal'))
        other_menu = flow.rollout('ablation_id_menu',test,('llm_skill_fe',),skill,
                                  extended=not flow.extended,reference_stage='id300')
        three,four = (other_menu,original) if flow.extended else (original,other_menu)
        def recipes(record):
            return [candidate for candidate in record.get('candidates',[]) if candidate.get('recipe')]

        def base(candidate):
            return candidate['recipe']['base']=='COARSE80_MPC'

        def borrowed(candidate):
            return any(region['source']=='COARSE80_MPC' for region in candidate['recipe']['regions'])

        base_cases = sum(any(base(c) for c in recipes(record)) for record in four)
        borrowed_cases = sum(any(borrowed(c) for c in recipes(record)) for record in four)
        used_cases = sum(any(base(c) or borrowed(c) for c in recipes(record)) for record in four)
        used_by_winner = sum(any(c['index']==record['winner'] and (base(c) or borrowed(c))
                                 for c in recipes(record)) for record in four)
        available = 0
        for row in test:
            reference = flow.shared/'four'/'id300'/'cases'/row['source_task_id']/'references'/'reference.json'
            if reference.is_file():
                available += 'COARSE80_MPC' in read(reference)['payload']['reference_fields']
        paired_table(out/'menu',dict(three=three,four=four),uniform,cap,
                     dict(I5_COARSE80=('four','three')),winner=tag,
                     coarse80_available=available, coarse80_used=used_cases,
                     coarse80_base=base_cases, coarse80_borrowed=borrowed_cases,
                     coarse80_used_by_winner=used_by_winner,
                     request_protocol=flow.config['policy'])


def pool_diagnostics(flow, test, originals, uniform, out):
    """Rescore the actual proposals. Different rankings never regenerate recipes."""
    original_by_case = {row['case']: row for row in originals}
    native_step = flow.policy.probe
    cap = flow.config['cap']

    def evaluate(row):
        stored = out/'cases'/row['source_task_id']/'RESULT.json'
        if stored.is_file():
            return read(stored)
        original = original_by_case[row['task_key']]
        case = flow.out/'id300'/'cases'/row['source_task_id']
        choices = original.get('candidates',[])
        designs = {c['design'] for c in choices if 'design' in c}
        setup = original['reference_eqfe']
        def total_fe():
            return sum(len(file.read_bytes().splitlines()) for design in designs
                       if (file := case/'paths'/design/'FE_attempts.jsonl').is_file())

        baseline = stored.parent/'BEFORE.json'
        if not baseline.is_file():
            bind(baseline,dict(FE=total_fe()))
        before = read(baseline)['FE']

        def complete(entry, losing=0, requests=(), winner_screen_cost=0):
            if not entry or 'design' not in entry:
                result = missing(setup,'No candidate for diagnostic',losing)
            else:
                final = flow.numerical(path,row,flow.bundled_data,case,entry['design'],cap)
                excess = max(0,winner_screen_cost-final.get('total_FE',0))
                result = measured(final,setup,losing+excess)
            return dict(result,case=row['task_key'],requests=list(requests))

        def history(design):
            saved = case/'paths'/design/'checkpoint.json'
            return read(saved)['history'] if saved.is_file() else []

        def measured_at(design, step):
            entries = history(design)
            if len(entries) <= step and step:
                trial = flow.numerical(path,row,flow.bundled_data,case,design,step)
                entries = history(design)
                if len(entries) <= step:
                    return dict(status='failed',total_FE=trial['total_FE'])
            if len(entries) <= step:
                ledger = case/'paths'/design/'FE_attempts.jsonl'
                spent = len(ledger.read_bytes().splitlines()) if ledger.is_file() else 0
                return dict(status='failed',total_FE=spent)
            entry=entries[step]
            return dict(status='valid',total_FE=entry['fe'], **{f'C{step}':entry['compliance']})

        requests = original.get('requests',[])
        first = complete(next(iter(choices),None),requests=requests[:1])
        scores = {f'C{native_step}':original}
        winners = {f'C{native_step}':original.get('winner')}
        for step in (0,18,30):
            if step == native_step:
                continue
            entries = {design:measured_at(design,step) for design in sorted(designs)}
            pool = [dict(c,prefix=entries[c['design']]) for c in choices if 'design' in c]
            winner,_ = shortlist_winner(pool,step,history)
            generation = {}
            if flow.policy.feedback:
                generation = {c['design']:c['prefix'].get('total_FE',0)
                              for c in choices[:-1] if 'design' in c}
            costs = {design:max(prefix['total_FE'],generation.get(design,0))
                     for design,prefix in entries.items()}
            selected = winner['design'] if winner else None
            losing = sum(cost for design,cost in costs.items() if design!=selected)
            result = complete(winner,losing,requests,costs.get(selected,0))
            scores[f'C{step}'] = result
            winners[f'C{step}'] = winner['index'] if winner else None
        result = dict(first=first, rankings=scores,winners=winners, supplemental_FE=total_fe()-before)
        dump(stored,result)
        return result

    with ThreadPoolExecutor(max_workers=min(flow.args.case_workers,len(test))) as threads:
        results = list(threads.map(evaluate,test))
    native = f'C{native_step}'
    arms = {key:[trial['rankings'][key] for trial in results] for key in ('C0','C18','C30')}
    arms['first_direct'] = [trial['first'] for trial in results]
    contrasts = {f'I4_{key}_vs_{native}':(key,native) for key in ('C0','C18','C30') if key!=native}
    contrasts['I3_first_vs_three'] = ('first_direct',native)
    paired_table(out,arms,uniform,cap,contrasts,native_ranking=native,
                 changed_winners={key:sum(trial['winners'][key]!=trial['winners'][native]
                                           for trial in results) for key in ('C0','C18','C30')},
                 supplemental_FE=sum(trial['supplemental_FE'] for trial in results))
