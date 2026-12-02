"""Deterministic Train1000 partition, evidence and Skill compilation."""
from collections import Counter, defaultdict
import hashlib
import json
from statistics import median
from zipfile import ZipFile

import numpy as np

from .data import DATA, physical, read
from .method import PROMPT_MARKER, build_prompt

UNUSABLE = {'reply_failed', 'projection_failed'}
RULE_FIELDS = ('id', 'categories', 'when', 'layout', 'avoid', 'supports', 'counterexamples')
TEACHER_HEADER = """You distill physical layout rules for SPhyR warm starts of 64x64 SIMP/OC.
Infer conditional, transferable rules only from the supplied Train-Evidence trajectories.
Coordinates are bottom-left x/right y/up. Pooled 8x8 density illustrations are top row first,
digits 0–9, with 9 meaning about full material. Initial compliance is diagnostic.
Use final OC steps, final compliance, convergence state and projection/reply failures.
Near-equal compliance acceleration means both methods genuinely converge, fewer OC steps,
and strictly less than 1% absolute relative difference in converged compliance.
Find what to draw and when to avoid it. Never copy a layout or case ID into inference guidance.
Return a JSON object only. Case IDs belong only in evidence arrays.
A rule has fields id, categories, when, layout, avoid, supports, counterexamples.
categories is a nonempty array of allowed category strings, when/layout/avoid are strings,
supports and counterexamples are arrays of case IDs from the evidence.
New rules need support from at least two distinct physical_group IDs. Include contrary
results where relevant and condition any recommendation on the actual physics.
Rule order is priority order, highest first.
"""


def stable_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def digest(value):
    return hashlib.sha256(stable_json(value).encode()).hexdigest()


def case_id(row):
    return row['task_key']


def profile(p):
    supports = p['support_xy']
    edges = [(axis, value) for axis in (0, 1) for value in (0, 1)
             if all(xy[axis] == value for xy in supports)]
    support = 'edge' if edges else 'distributed'
    if len(supports) == 1:
        support = 'single'
    elif len(supports) > 4:
        support += '-extended'
    load = 'one-load' if len(p['forces']) == 1 else 'multiple-loads'
    v = np.sum(p['forces'], axis=0)
    if np.linalg.norm(v) < 1e-10:
        direction = 'balanced'
    else:
        angle = np.arctan2(v[1], v[0])
        direction = ('x' if abs(np.cos(angle)) > 0.9239 else 'y'
                     if abs(np.sin(angle)) > 0.9239 else 'diagonal')
    return f'{support}/{load}', direction


def partition(train, target=200):
    """Keep provenance groups and identical layouts with rescaled loads together."""
    parents = {case_id(row): case_id(row) for row in train}
    families = {}
    seen = {}
    meta = {}

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    with ZipFile(DATA/'physical.zip') as archive:
        for row in train:
            key = case_id(row)
            p, _, _ = physical(row, archive)
            # Same nodal locations, directions and support axes, even with a different VF
            # or overall force scale. Provenance groups are preserved as well.
            force = np.asarray(p['forces'])
            direction = (force / np.linalg.norm(force)).round(7)
            direction[direction == 0] = 0
            family = digest([p['elements_xy'], p['load_xy'], direction.tolist(),
                             p['support_xy'], p['support_axes']])
            families[key] = family
            for group in (('manifest', row['group_id']), ('layout', family)):
                previous = seen.setdefault(group, key)
                parents[root(key)] = root(previous)
            category, direction_class = profile(p)
            meta[key] = dict(category=category, stratum=[category, direction_class, row['vf_bin']])

    groups = defaultdict(list)
    for key in parents:
        groups[root(key)].append(key)
    strata = defaultdict(list)
    for keys in groups.values():
        key = min(keys)
        group = digest(sorted({families[item] for item in keys}))
        stratum = tuple(Counter(tuple(meta[item]['stratum']) for item in keys).most_common(1)[0][0])
        strata[stratum].append((group, sorted(keys)))
        for item in keys:
            meta[item]['physical_group'] = group

    # Prioritize the same sampling fraction in each stratum, with a seeded tie break.
    ranked = []
    for stratum, members in strata.items():
        members.sort(key=lambda pair: digest(['train-dev-v1', pair[0]]))
        seen_count = 0
        total = sum(len(keys) for _, keys in members)
        for group, keys in members:
            ranked.append(((seen_count + len(keys)/2)/total, group, keys))
            seen_count += len(keys)

    # Exact 200 with indivisible groups. Retain the earliest feasible stratified choices.
    allocations = {0: ()}
    for _, _, keys in sorted(ranked):
        for count, combination in list(allocations.items()):
            new = count + len(keys)
            if new <= target and new not in allocations:
                allocations[new] = combination + tuple(keys)
        if target in allocations:
            break
    if target not in allocations:
        raise ValueError('Cannot obtain the requested number of Train-Dev cases without splitting physical groups')
    dev_ids = set(allocations[target])
    evidence = [row for row in train if case_id(row) not in dev_ids]
    dev = [row for row in train if case_id(row) in dev_ids]
    return evidence, dev, meta


def paired(result, reference):
    if result['status'] != 'converged' or reference['status'] != 'converged':
        return dict(saved=None, gain=None, win=False, strong=False, fast=False)
    saved = reference['stop_step'] - result['stop_step']
    gain = 100 * (reference['Cfinal'] - result['Cfinal']) / reference['Cfinal']
    return dict(saved=saved, gain=gain, win=saved > 0 and gain > 0,
                strong=saved > 0 and gain > 1, fast=saved > 0 and abs(gain) < 1)


def summary(results, refs):
    measurements = {key: paired(value, refs[key]) for key, value in results.items()}
    count = len(results)
    fast_steps = [p['saved'] for p in measurements.values() if p['fast']]
    statuses = Counter(r['status'] for r in results.values())
    return dict(
        count=count, wins=sum(p['win'] for p in measurements.values()),
        strong=sum(p['strong'] for p in measurements.values()), fast=len(fast_steps),
        fast_steps_median=median(fast_steps) if fast_steps else None,
        converged=statuses['converged'], unusable=sum(statuses[s] for s in UNUSABLE),
        statuses=dict(statuses))


def comparison(candidate, parent, refs):
    if candidate.keys() != parent.keys() or candidate.keys() != refs.keys() or not candidate:
        raise ValueError('Paired evaluation requires the same nonempty set of cases')
    q, p = summary(candidate, refs), summary(parent, refs)
    delta_w = q['wins'] - p['wins']
    return dict(candidate=q, parent=p, delta_w=delta_w, delta_f=q['fast']-p['fast'],
                passed=delta_w >= 3 and q['converged'] >= p['converged'] and q['unusable'] <= p['unusable'])


def result_label(result, ref):
    metrics = paired(result, ref)
    if metrics['win']:
        return 'win'
    if metrics['fast']:
        return 'fast'
    if metrics['saved'] is None:
        return f"{result['status']}-vs-{ref['status']}"
    return 'mixed-or-worse'


def representatives(rows, meta, results, refs, limit):
    """Rotate through outcome types and independent physical groups."""
    by_outcome = defaultdict(list)
    for row in rows:
        key = case_id(row)
        by_outcome[result_label(results[key], refs[key])].append(row)
    for entries in by_outcome.values():
        entries.sort(key=lambda row: digest(['representative', case_id(row)]), reverse=True)
    chosen, groups = [], set()
    while len(chosen) < limit and any(by_outcome.values()):
        for label in sorted(by_outcome):
            while by_outcome[label]:
                row = by_outcome[label].pop()
                group = meta[case_id(row)]['physical_group']
                if group not in groups:
                    groups.add(group)
                    chosen.append(row)
                    break
            if len(chosen) == limit:
                break
    return chosen


def diagnostic(rows, meta, previously, results, refs, library, limit=100):
    by_group = defaultdict(list)
    for row in rows:
        by_group[meta[case_id(row)]['category']].append(row)
    active_categories = {category for rule in library for category in rule['categories']}

    def priority(row):
        key = case_id(row)
        label = result_label(results[key], refs[key]) if key in results else 'unseen'
        trouble = label not in {'win', 'fast'}
        return key in previously, not trouble, digest(['diagnostic', len(previously), key])

    categories = sorted(by_group, key=lambda cat: (cat not in active_categories, cat))
    for cat in categories:
        by_group[cat].sort(key=priority, reverse=True)
    selected = []
    groups = {meta[key]['physical_group'] for key in previously}
    while any(by_group.values()) and len(selected) < limit:
        for cat in categories:
            entries = by_group[cat]
            while entries:
                row = entries.pop()
                key = case_id(row)
                group = meta[key]['physical_group']
                if key not in previously and group not in groups:
                    groups.add(group)
                    selected.append(dict(case=key, category=cat, reason=(
                        'rule coverage and historical outcome' if cat in active_categories
                        else 'undercovered category and historical outcome')))
                    break
            if len(selected) == limit:
                break
    return selected


def evidence_row(row, meta, methods, folders):
    key = case_id(row)
    p, _, _ = physical(row)
    values = {}
    for name, results in methods.items():
        if key not in results:
            continue
        r = results[key]
        trajectory = folders[name]/'history.json'
        archive = folders[name]/'initial.npz'
        outcome = {k: r[k] for k in ('status', 'stop_step', 'C0', 'C500', 'Cfinal',
                                     'volume_error', 'FE') if k in r}
        outcome.update(paired(r, methods['U'][key]))
        if trajectory.exists():
            history = read(trajectory)
            outcome['curve'] = [[h['step'], round(h['compliance'], 6)]
                                for h in history if h['step'] in (0, 10, 50, 100, 250, 500, 1000, 1500, 2000)]
        if archive.exists():
            with np.load(archive, allow_pickle=False) as layout:
                pooled = layout['density'].reshape((64,64), order='F').reshape(8,8,8,8).mean(axis=(1,3))
            outcome['initial_8x8'] = [''.join(map(str, line)) for line in np.rint(pooled*9).astype(int)]
        values[name] = outcome
    return dict(case=key, physical_group=meta[key]['physical_group'],
                category=meta[key]['category'], physical=p, methods=values)


def validate_rule(rule, categories, meta, allowed_ids, *, require_two):
    import re

    if not isinstance(rule, dict) or set(rule) != set(RULE_FIELDS):
        raise ValueError('Invalid rule fields')
    if not isinstance(rule['id'], str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,48}', rule['id']):
        raise ValueError('Invalid rule ID')
    for field in ('when', 'layout', 'avoid'):
        value = rule[field]
        if not isinstance(value, str) or not value.strip() or len(value) > 5000:
            raise ValueError(f'Invalid rule text: {field}')
    for field in ('categories', 'supports', 'counterexamples'):
        values = rule[field]
        if not isinstance(values, list) or any(not isinstance(x, str) for x in values):
            raise ValueError(f'Invalid rule list: {field}')
    if not rule['categories'] or set(rule['categories']) - set(categories):
        raise ValueError('Unknown physical category')
    if set(rule['supports'] + rule['counterexamples']) - allowed_ids:
        raise ValueError('Rule cites an unavailable Train-Evidence case')
    if not rule['supports'] or (require_two and len({meta[key]['physical_group'] for key in rule['supports']}) < 2):
        raise ValueError('Rule lacks independent supported cases')
    return rule


def render_rules(rules):
    return '\n\n'.join(f"### {r['id']}\nApply when: {r['when']}\n"
                      f"Lay out the density grid: {r['layout']}\nAvoid when: {r['avoid']}"
                      for r in rules)


def render_skill(rules):
    common = ('Identify the load and support geometry, target volume and plausible load paths. '
              'Apply only rules whose conditions match and whose avoidance conditions do not. '
              'Resolve conflicts by rule order and use the base SPhyR instructions when no rule applies. '
              'Keep the requested R01–R64 grid-only output.')
    return f'# SPhyR warm-start Skill\n\n{common}\n\n' + '\n\n'.join(
        f"Categories: {', '.join(r['categories'])}\n\n{render_rules([r])}" for r in rules) + '\n'


def inference_prompt(p, rules):
    base = build_prompt(p, 64)
    rules_text = case_rule_text(profile(p)[0], rules)
    if not rules_text:
        return base
    guidance = ('SIMP/OC warm-start layout guidance for this case. Apply conditional rules only '
                'when the stated conditions hold and the avoidance conditions do not hold. '
                'Resolve conflicts in rule order. Keep the base grid output format.\n\n'
                + rules_text + '\n\n')
    return base.replace(PROMPT_MARKER, guidance + PROMPT_MARKER, 1)


def case_rule_text(category, rules):
    return render_rules([r for r in rules if category in r['categories']])


def version_id(rules):
    if not rules:
        return 'B'
    contents = [{k: r[k] for k in ('id','categories','when','layout','avoid')} for r in rules]
    return 'skill-' + digest(contents)[:20]
