"""Bounded Skill edits from matched Train1000 rollouts and version selection."""
from collections import defaultdict, deque
from copy import deepcopy
from statistics import mean

from distill import SLOTS, render_skill, teacher_result, text_file
from experiment import measured
from initskill.methods.report07_complete_v1.common import digest, sha
from numerics import path
from results import acceptance, paired

BASELINE = 'llm_fe'
ROUNDS = {
    's2': ('generation', ('reference_rules', 'layout_rules')),
    's3': ('feedback', ('feedback_rules',)),
    's4': ('conflicts', SLOTS),
}


def make_panel(records, size):
    buckets = defaultdict(list)
    for record in records:
        vf = record.get('volume_fraction', 0)
        fields = record.get('reference_fields', {})
        disagreement = (sum(max(values)-min(values) for values in zip(
            *(sum(field, []) for field in fields.values()))) / 64 if fields else -1)
        stratum = (vf <= .15, vf > .30, disagreement >= .25, min(len(record.get('loads', [])), 3))
        buckets[stratum].append(record['case_id'])
    # Proportional representation plus one case per stratum where the size permits.
    queues = {k:deque(sorted(v,key=lambda case:digest(['panel',case]))) for k,v in buckets.items()}
    size = min(size,len(records))
    panel = []
    for key in sorted(queues,key=lambda k:digest(k)):
        if len(panel) == size:
            break
        panel.append(queues[key].popleft())
    rest = sorted((case for queue in queues.values() for case in queue),
                  key=lambda case:digest(['panel-rest',case]))
    return panel + rest[:size-len(panel)]


def trial_map(results):
    return {r['case']:r for r in results}


def paired_arms(left, right):
    a, b = left[0]['arm'], right[0]['arm']
    return paired(left+right,a,b)


def gain(challenger, baseline):
    a,b = challenger['C_at_501'],baseline['C_at_501']
    return None if a is None or b is None else 100*(1-a/b)


def status_for(result):
    return [r['status'] for r in result.get('requests', [])]


def comparable_rollout(result):
    return result['C_at_501'] is not None and status_for(result)==['ok','ok']


def choose_examples(base, current, previous=None, limit=24):
    """Mix material regressions, successes, and neutral controls."""
    base, current = trial_map(base), trial_map(current)
    previous = trial_map(previous or [])
    candidates = []
    for case in sorted(base.keys() & current.keys()):
        b,a = base[case],current[case]
        if not (comparable_rollout(a) and comparable_rollout(b)):
            continue
        change = gain(a,b)
        conv = int(a['budget_converged']) - int(b['budget_converged'])
        old = previous.get(case)
        delta = gain(a,old) if old and comparable_rollout(old) else None
        candidates.append((case,change,conv,delta))
    regressions = sorted(candidates,key=lambda x:(x[2],min(x[1],x[3] if x[3] is not None else x[1]),x[0]))
    wins = sorted(candidates,key=lambda x:(-x[2],-x[1],x[0]))
    neutral = sorted(candidates,key=lambda x:(abs(x[1]), x[0]))
    selected = []
    quota = max(1,limit//3)
    for group in (regressions,wins,neutral):
        keep = [r[0] for r in group if r[0] not in selected]
        selected.extend(keep[:min(quota,limit-len(selected))])
    return selected


def short_prefix(candidate):
    prefix = candidate.get('prefix',{})
    fe = prefix.get('feedback')
    if not fe:
        return {'status':prefix.get('status'), 'error':prefix.get('error')}
    summary = {k:fe[k] for k in ('C0','C10','C20','C30') if k in fe}
    cells = set()
    for key in ('strain_energy_share30','compliance_sensitivity_share30'):
        grid = fe.get(key)
        if grid:
            hot = sorted(((value,x,y) for y,line in enumerate(grid)
                          for x,value in enumerate(line)),reverse=True)[:2]
            cells.update((x,y) for _,x,y in hot)
    # Store positions in the existing bottom-left 8×8 coordinate frame.
    summary['spatial_cells_8x8'] = [
        dict(x=x,y=y,density0=candidate['density0'][y][x],
             density30=fe['density30'][y][x],
             energy_share30=fe['strain_energy_share30'][y][x],
             sensitivity_share30=fe['compliance_sensitivity_share30'][y][x])
        for x,y in sorted(cells)]
    return summary


def compact_arm(result):
    return dict(
        winner=result['winner'], C_at_501=result['C_at_501'],
        budget_converged=result['budget_converged'], total_eqfe=result['total_eqfe'],
        candidates=[dict(index=c['index'],recipe=c.get('recipe'),material_moved=c.get('material_moved'),
                         feedback_before_candidate3=short_prefix(c) if c['index'] in (1,2) else None,
                         own_prefix_C30=c.get('prefix',{}).get('C30'))
                    for c in result['candidates']],
    )


def audit_alternatives(row, data, case, result, cap):
    """Offline counterfactual scores. They never change a recorded winner or FE bill."""
    candidates = {c['design']:c for c in reversed(result.get('candidates',[]))
                  if c.get('prefix',{}).get('status')=='valid'}
    prefix_fe = sum(c['prefix']['total_FE'] for c in candidates.values())
    alternatives = []
    for key,c in candidates.items():
        losing = prefix_fe-c['prefix']['total_FE']
        # Keep attempted FE from invalid layouts in the common cost, too.
        failed = {x['design']:x for x in result['candidates'] if 'design' in x
                  and x.get('prefix',{}).get('status')!='valid'}
        losing += sum(x['prefix'].get('total_FE',0) for x in failed.values())
        score = measured(path(row,data,case,key,cap),result['reference_eqfe'],losing)
        alternatives.append(dict(index=c['index'],C30=c['prefix']['C30'],C_at_501=score['C_at_501'],
                                 budget_converged=score['budget_converged'],
                                 total_eqfe=score['total_eqfe']))
    return alternatives


def diagnose(case_id, record, baseline, current, previous=None, audited=None):
    item=dict(case_id=case_id,loads=record['loads'],supports=record['supports'],
              volume_fraction=record['volume_fraction'],
              baseline=compact_arm(baseline),current=compact_arm(current))
    if previous is not None and comparable_rollout(previous):
        item['previous_version']=compact_arm(previous)
    if audited:
        item['offline_loser_audit']=audited
    return item


def apply_edits(parent, operations, eligible, sections):
    if not isinstance(operations,list) or len(operations)>2:
        raise ValueError('Expected zero to two rule edits')
    edited = deepcopy(parent)
    touched = set()
    for op in operations:
        required={'op','section','index','text','case_ids','reason'}
        if set(op)!=required or op['op'] not in ('add','replace','delete') or op['section'] not in sections:
            raise ValueError('Invalid edit or section')
        change,slot,index = op['op'],op['section'],op['index']
        evidence=op['case_ids']
        if (not isinstance(evidence,list) or len(set(evidence))<2
                or not set(evidence)<=eligible[slot]
                or not isinstance(op['reason'],str) or not op['reason'].strip()
                or len(op['reason'])>1200):
            raise ValueError('Each edit requires two eligible paired cases and a reason')
        rules=parent[slot]
        if change=='add':
            if index is not None:
                raise ValueError('Add edits require null index')
        elif type(index) is not int or not 1<=index<=len(rules) or (slot,index) in touched:
            raise ValueError('Replace/delete must uniquely target a 1-based parent rule index')
        else:
            touched.add((slot,index))
        text=op['text']
        if change=='delete':
            if text is not None:
                raise ValueError('Delete edits require null text')
        elif (not isinstance(text,str) or not 1<=len(text.strip())<=1000
              or any(mark in text for mark in ('{{','\n','```'))):
            raise ValueError('Invalid rule text')
    # Apply replacements/deletions in descending index order so IDs refer to the parent.
    for op in sorted(operations,key=lambda x:x['index'] or 0,reverse=True):
        rules=edited[op['section']]
        if op['op']=='delete':
            del rules[op['index']-1]
        else:
            new=dict(text=op['text'].strip(),case_ids=op['case_ids'])
            if op['op']=='add':
                rules.append(new)
            else:
                rules[op['index']-1]=new
    if not any(edited.values()):
        raise ValueError('A revision needs at least one distilled rule')
    return edited


def propose_patch(api,out,version,parent,evidence,prompts,teacher):
    theme,sections=ROUNDS[version]
    ids={item['case_id'] for item in evidence}
    eligible={slot:ids for slot in SLOTS}
    eligible['feedback_rules']={
        item['case_id'] for item in evidence
        if all(any(c['feedback_before_candidate3'] and
                   c['feedback_before_candidate3'].get('C30') is not None
                   for c in item[arm]['candidates']) for arm in ('baseline','current'))}
    if all(len(eligible[slot])<2 for slot in sections):
        return [],parent
    payload=dict(version=version,theme=theme,allowed_sections=sections,
                 fixed_priors=prompts['priors'],parent_rules=parent,
                 eligible_case_ids={k:sorted(v) for k,v in eligible.items()},paired_train_rollouts=evidence)

    def check(item):
        edits=item['edits']
        apply_edits(parent,edits,eligible,sections)
        return edits

    edits=teacher_result(api,out,'patch_'+version,prompts['revise'],payload,check,teacher,6500)
    return edits,apply_edits(parent,edits,eligible,sections)


def write_version(out, version, rules, template):
    target=out/'evolution'/version/'Skill.md'
    rendered=render_skill(template,rules)
    if target.is_file() and target.read_text(encoding='utf-8')!=rendered:
        raise ValueError(f'Existing {version} text differs; use a new run directory')
    if not target.is_file():
        text_file(target,rendered)
    return dict(path=str(target.relative_to(out)),sha256=sha(target),rules=rules)


def version_selection(by_version, baseline, min_coverage):
    comparisons={}
    eligible=[]
    for version,rows in by_version.items():
        comparison=paired_arms(rows,baseline)
        gate=acceptance(comparison,min_coverage)
        comparisons[version]=dict(paired=comparison,acceptance=gate)
        if gate['passed']:
            eligible.append(version)
    # Rank on the intersection so missing outcomes cannot improve a version's ranking.
    base=trial_map(baseline)
    options={version:trial_map(by_version[version]) for version in eligible}
    common=sorted(case for case,b in base.items() if b['C_at_501'] is not None
                  and all(case in a and a[case]['C_at_501'] is not None for a in options.values()))
    for version,a in options.items():
        values=[gain(a[case],base[case]) for case in common]
        comparisons[version]['common_gain_pct']=mean(values) if values else None
        comparisons[version]['common_worse_gt1']=sum(x< -1 for x in values)
    def rank(version):
        item=comparisons[version]
        score=item['common_gain_pct']
        p=item['paired']
        return (-round(score,6),item['common_worse_gt1'],-p['budget_converged_delta'],
                round(p['mean_fe_delta'],6),version)
    selected=min(eligible,key=rank) if eligible and common else None
    return dict(selected=selected,common_pairs=len(common) if eligible else 0,
                comparisons=comparisons)
