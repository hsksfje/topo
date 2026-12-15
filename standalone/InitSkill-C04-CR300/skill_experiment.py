"""Frozen Skill prompts and paired comparison with the returned no-Skill ID300."""
from math import isfinite
from statistics import mean, median

import numpy as np

from initskill.methods.report07_complete_v1.common import dump, read
from locking import atomic_replace

SCREEN_ARMS = ('blind', 'feedback')
FEATURES = ('load_count', 'support_count', 'volume_fraction', 'reference_disagreement')
REQUEST_LABELS = ('blind', 'first', 'revision_2', 'revision_3')


def load_skill(file):
    frozen = read(file)
    rules = frozen['rules']
    if not isinstance(rules, list) or not rules:
        raise ValueError('Expected a non-empty frozen Skill rule list')
    for rule in rules:
        if (rule['feature'] not in FEATURES or rule['op'] not in ('>=', '<=', '<')
                or not isfinite(rule['threshold']) or not rule['advice']
                or len(set(rule['evidence'])) < 2):
            raise ValueError('Invalid frozen Skill rule')
    guidance = frozen.get('guidance', {})
    if guidance and (set(guidance) not in (set(REQUEST_LABELS), {*REQUEST_LABELS, 'single'}) or
                     any(not isinstance(v, str) or not v.strip() for v in guidance.values())):
        raise ValueError('Skill guidance must cover all screening request labels')
    return frozen


def match_rules(payload, rules):
    tables = np.asarray(list(payload['reference_fields'].values()))
    features = dict(load_count=len(payload['loads']), support_count=len(payload['supports']),
                    volume_fraction=payload['volume_fraction'],
                    reference_disagreement=float(np.ptp(tables, axis=0).mean()))
    matched = []
    for rule in rules:
        value, threshold = features[rule['feature']], rule['threshold']
        fires = {'>=': value >= threshold, '<=': value <= threshold, '<': value < threshold}[rule['op']]
        if fires:
            matched.append(rule)
    return features, matched


def load_baseline(file, identity, tasks, arms=SCREEN_ARMS):
    data = read(file)
    for key in ('data', 'model', 'reasoning', 'cap', 'prefix', 'selector'):
        if data[key] != identity[key]:
            raise ValueError(f'Historical no-Skill protocol mismatch: {key}')
    expected = {(task['task_key'], arm) for task in tasks for arm in arms}
    selected = [row for row in data['records'] if row['arm'] in arms]
    records = {(row['case'], row['arm']): row for row in selected}
    if set(records) != expected or len(selected) != len(expected):
        raise ValueError('Historical baseline must contain all requested arms for every original ID300 case')
    return data['source_archive'], records


def describe(records):
    summary = dict(cases=len(records),
                   converged=sum(r['status'] == 'converged' for r in records),
                   budget_converged=sum(r.get('budget_converged', False) for r in records),
                   failures=sum(r['status'] not in ('converged', 'censored') for r in records),
                   usable=sum(isfinite(r.get('C_cap') or 0) and (r.get('C_cap') or 0) > 0 for r in records))
    for key in ('total_eqfe', 'losing_FE', 'stop_step'):
        values = [r[key] for r in records if r.get(key) is not None]
        summary['mean_'+key] = mean(values) if values else None
    for key in ('attempts', 'input_tokens', 'output_tokens'):
        summary[key] = sum(r.get('model_cost', {}).get(key, 0) for r in records)
    return summary


def paired(challenger, baseline, keys):
    result = dict(n=len(keys))
    for name, source in (('challenger', challenger), ('baseline', baseline)):
        result[name] = describe([source[k] for k in keys])
    for metric in ('C_cap', 'C_at_501'):
        gains = []
        for k in keys:
            a, b = challenger[k].get(metric), baseline[k].get(metric)
            if a is not None and b is not None and isfinite(a) and isfinite(b) and a > 0 and b > 0:
                gains.append(100 * (1 - a/b))
        worse = sum(g < -1 for g in gains)
        result[metric] = dict(pairs=len(gains), mean=mean(gains) if gains else None,
                              median=median(gains) if gains else None,
                              better_gt_1=sum(g > 1 for g in gains), worse_gt_1=worse,
                              regression_rate=worse/len(gains) if gains else None)
    return result


def compare(out, current_records, historical, source):
    current_records = list(current_records)
    use_single = any(r['arm'] == 'single' for r in current_records)
    arms = ('single', *SCREEN_ARMS) if use_single else SCREEN_ARMS
    now, old = {}, {}
    for arm in arms:
        now[arm] = {r['case']: r for r in current_records if r['arm'] == arm}
        old[arm] = {case: r for (case, name), r in historical.items() if name == arm}
    pairs = {}
    for arm in arms:
        if old[arm]:
            pairs[f'Skill {arm} vs historical {arm}'] = paired(now[arm], old[arm], sorted(now[arm]))
    if 'single' in now:
        for arm in SCREEN_ARMS:
            pairs[f'Skill {arm} vs Skill single'] = paired(
                now[arm], now['single'], sorted(now[arm].keys() & now['single'].keys()))
    pairs['Skill feedback vs Skill blind'] = paired(
        now['feedback'], now['blind'], sorted(now['feedback'].keys() & now['blind'].keys()))
    dump(out/'SKILL_COMPARISON.json', dict(baseline=source, paired=pairs))
    lines = [
        '# 冻结 Skill 初始化 · ID300 配对结果', '',
        f'历史基线来自 `{source}`。每行的两边都按该行已结算的相同工况计数。',
        '柔度分母只包含双方有有效柔度的工况。改善率为正表示柔度更低。跨设备时间不用于排名。', '',
        '| 配对 | 已配对数 | 真收敛 | 预算内真收敛 | 失败 | 平均总等效 FE | C500 改善 | 等 501 FE 改善 | 改善／退化超过 1%（等 FE） |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for name, row in pairs.items():
        a, b = row['challenger'], row['baseline']
        convergence = f"{a['converged']} / {b['converged']}"
        budget = f"{a['budget_converged']} / {b['budget_converged']}"
        failure = f"{a['failures']} / {b['failures']}"
        costs = ' / '.join(f'{v:.2f}' if v is not None else '—'
                           for v in (a['mean_total_eqfe'], b['mean_total_eqfe']))
        c500, equal_fe = (row[key] for key in ('C_cap', 'C_at_501'))
        quality = [
            f"{v['mean']:+.3f}%（{v['pairs']}）" if v['mean'] is not None else '—'
            for v in (c500, equal_fe)
        ]
        tails = f"{equal_fe['better_gt_1']} / {equal_fe['worse_gt_1']}"
        lines.append(f"| {name} | {row['n']} | {convergence} | {budget} | {failure} | "
                     f"{costs} | {quality[0]} | {quality[1]} | {tails} |")
    file = out/'SKILL_COMPARISON.md'
    temporary = file.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    atomic_replace(temporary,file)
