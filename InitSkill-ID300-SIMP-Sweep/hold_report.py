"""Export same-profile and common-physics comparisons for the hold sweep."""
import gzip
import json
import math
from statistics import mean

from report import BASELINE, gain, write_csv
from storage import dump

METRICS = {
    'raw_C500': 'C500',
    'raw_eqFE501': 'C_total_eqFE501',
    'common_C500': 'C500_common_eval',
    'common_eqFE501': 'C_total_eqFE501_common_eval',
}
OLD_METRICS = {'common_C500': 'C500', 'common_eqFE501': 'C_total_eqFE501'}


def profile_ids(profiles, part):
    ids = sorted(p['id'] for p in profiles if p['id'] != BASELINE)
    return ids[0 if part == 'A' else 1::2]


def load_reference(file, part, cases, profiles, metadata):
    with gzip.open(file, 'rt', encoding='utf-8') as stream:
        data = json.load(stream)
    if (data['part'] != part or data['dataset'] != metadata
            or set(data['outcomes']) != set(profile_ids(profiles, part))):
        raise ValueError('Historical reference does not match the requested part or frozen dataset')
    expected = {c['case_id']: c for c in cases}
    for group in data['outcomes'].values():
        if set(group) != set(expected):
            raise ValueError('Missing historical ID300 cases')
        for case_id, arms in group.items():
            if set(arms) != {'U', 'S'}:
                raise ValueError(f'Missing historical arms for {case_id}')
            for arm, row in arms.items():
                baseline = expected[case_id]['baseline'][arm]
                if (row['source_sha256'] != baseline['source_x_sha256']
                        or not math.isfinite(row['C50_launch']) or row['C50_launch'] <= 0):
                    raise ValueError(f'Historical start or C50 differs for {case_id}/{arm}')
    return data['outcomes']


def row_for(profile, case, arms, old):
    u, s = arms['U'], arms['S']
    row = dict(profile=profile['id'], case=case['case_id'], skill_method=s['actual_method'])
    for name, arm in (('U', 'U'), ('Skill', 'S')):
        current, prior = arms[arm], old[arm]
        for key in ('status', 'stop_step', 'total_eqFE', 'comparison_FE', 'C50_relative_error',
                    *METRICS.values()):
            row[f'{name}_{key}'] = current.get(key)
        for key in ('status', 'stop_step', 'total_eqFE', *OLD_METRICS.values()):
            row[f'{name}_old_{key}'] = prior.get(key)
        for name_of_metric, key in OLD_METRICS.items():
            row[f'{name}_hold_vs_switch_{name_of_metric}'] = (
                gain(current, {METRICS[name_of_metric]: prior.get(key)}, METRICS[name_of_metric]))
    for label, key in METRICS.items():
        row['Skill_vs_U_'+label] = gain(s, u, key)
    jointly = u['status'] == s['status'] == 'converged'
    faster = jointly and s['stop_step'] < u['stop_step']
    quality = row['Skill_vs_U_raw_C500']
    row.update(both_converged=jointly, Skill_faster=faster,
               double_win=bool(faster and quality is not None and quality > 0),
               faster_gain_gt1=bool(faster and quality is not None and quality > 1),
               faster_absdiff_lt1=bool(faster and quality is not None and abs(quality) < 1))
    return row


def summarize(profile, rows):
    summary = dict(profile=profile['id'], p=profile['penal'], rmin=profile['rmin'], move=profile['move'],
                   paired=len(rows))
    for name in ('U', 'Skill'):
        for status in ('converged', 'censored', 'failed'):
            summary[f'{name}_{status}'] = sum(row[f'{name}_status']==status for row in rows)
        summary[f'{name}_old_converged'] = sum(row[f'{name}_old_status']=='converged' for row in rows)
        comparable = [row for row in rows
                      if row[f'{name}_status'] == row[f'{name}_old_status'] == 'converged']
        saved = [row[f'{name}_old_stop_step']-row[f'{name}_stop_step'] for row in comparable]
        summary[f'{name}_hold_vs_switch_jointly_converged'] = len(saved)
        summary[f'{name}_hold_vs_switch_faster'] = sum(value>0 for value in saved)
        summary[f'{name}_hold_vs_switch_steps_saved_mean'] = mean(saved) if saved else None
    for label in ('both_converged', 'Skill_faster', 'double_win', 'faster_gain_gt1', 'faster_absdiff_lt1'):
        summary[label] = sum(row[label] for row in rows)
    numeric = [f'{name}_{label}' for name in ('U', 'Skill')
               for label in ('total_eqFE', 'old_total_eqFE', 'comparison_FE',
                             *(f'hold_vs_switch_{metric}' for metric in OLD_METRICS))]
    numeric += [f'Skill_vs_U_{metric}' for metric in METRICS]
    for key in numeric:
        values = [row[key] for row in rows if row[key] is not None]
        summary[key+'_mean'] = mean(values) if values else None
        summary[key+'_n'] = len(values)
    return summary


def publish_hold(out, db, cases, profiles, references):
    groups = {p['id']: {} for p in profiles}
    for profile, index, arm, result in db.execute('SELECT profile,idx,arm,result FROM outcomes ORDER BY idx'):
        groups[profile].setdefault(index, {})[arm] = json.loads(result)
    details, summaries = [], []
    for profile in profiles:
        history = references[profile['id']]
        rows = [row_for(profile, cases[i], arms, history[cases[i]['case_id']])
                for i, arms in groups[profile['id']].items() if set(arms) == {'U', 'S'}]
        details.extend(rows)
        summaries.append(summarize(profile, rows))
    write_csv(out/'hold_paired_id300.csv', details)
    write_csv(out/'hold_profiles_summary.csv', summaries)
    dump(out/'HOLD_SUMMARY.json', dict(paired=len(details), profiles=len(profiles),
         expected_pairs=len(profiles)*len(cases), replay_verified=sum(
             row[f'{arm}_C50_relative_error'] is not None for row in details for arm in ('U', 'Skill'))))
