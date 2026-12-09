"""Full-denominator arm summaries and pre-freeze, paired validation."""
from csv import DictWriter
from math import isfinite
from statistics import mean,median

from distill import text_file
from experiment import metrics
from initskill.methods.report07_complete_v1.common import dump


BUDGET = 501
NONCONVERGED_COST = BUDGET + 1


def convergence_cost(row):
    return row['total_eqfe'] if row['budget_converged'] else NONCONVERGED_COST


def has_compliance(row):
    value = row.get('C_at_501')
    return type(value) in (int, float) and isfinite(value) and value > 0


def uniform_gate(candidate, uniform, parent, cases, min_coverage):
    keyed = [{r['case']: r for r in arm} for arm in (candidate, uniform, parent)]
    if any(set(arm) != set(cases) for arm in keyed) or any(len(arm) != len(cases) for arm in
                                                           (candidate, uniform, parent)):
        raise ValueError('Gate requires one row per expected case in each arm')
    uniform_pair = paired(candidate + uniform, candidate[0]['arm'], 'uniform')
    parent_pair = paired(candidate + parent, candidate[0]['arm'], parent[0]['arm'])
    coverage = uniform_pair['valid_pairs'] / len(cases)
    gain = uniform_pair['mean_gain_pct']
    speed_delta = parent_pair['mean_convergence_cost_delta']
    checks = dict(coverage=coverage >= min_coverage,
                  uniform_compliance=gain is not None and gain >= 0,
                  uniform_budget_convergence=uniform_pair['budget_converged_delta'] >= 0,
                  faster_than_parent=speed_delta < 0)
    return dict(passed=all(checks.values()), checks=checks, coverage=coverage,
                vs_uniform=uniform_pair, vs_parent=parent_pair)


def paired(rows, a, b):
    by_arm = {arm:{r['case']:r for r in rows if r['arm']==arm} for arm in (a,b)}
    ids = sorted(by_arm[a].keys() & by_arm[b].keys())
    aligned = [(by_arm[a][i],by_arm[b][i]) for i in ids]
    gains = [100*(1-x['C_at_501']/y['C_at_501']) for x,y in aligned
             if has_compliance(x) and has_compliance(y)]
    return dict(method=a,baseline=b,cases=len(ids),valid_pairs=len(gains),
                mean_gain_pct=mean(gains) if gains else None,
                mean_relative_compliance_change_pct=-mean(gains) if gains else None,
                mean_convergence_cost_delta=mean(convergence_cost(x)-convergence_cost(y)
                                                 for x,y in aligned) if aligned else None,
                median_gain_pct=median(gains) if gains else None,
                better_gt1=sum(x>1 for x in gains),worse_gt1=sum(x< -1 for x in gains),
                budget_converged_delta=sum(x['budget_converged']-y['budget_converged'] for x,y in aligned),
                mean_fe_delta=mean(x['total_eqfe']-y['total_eqfe'] for x,y in aligned) if aligned else None)


def acceptance(comparison, min_coverage):
    c = comparison
    coverage = c['valid_pairs']/c['cases'] if c['cases'] else 0.
    gain = c['mean_gain_pct']
    convergence = c['budget_converged_delta']
    cost = c['mean_fe_delta']
    tol = 1e-9
    checks = {
        'paired_coverage':coverage>=min_coverage,
        'budget_convergence_non_decreasing':convergence>=0,
        'mean_budget_compliance_non_worsening':gain is not None and gain>=-tol,
        'positive_gain_on_quality_coverage_or_cost':
            gain is not None and (gain>tol or convergence>0 or cost < -tol),
    }
    return dict(passed=all(checks.values()),minimum_coverage=min_coverage,
                paired_coverage=coverage,checks=checks)


def report(folder, rows, arms, stage, identity, min_coverage, comparisons=None):
    defaults = [(a,b) for a,b in (
        ('llm_skill','llm'),('llm_fe','llm'),('llm_skill_fe','llm_fe'),
        ('llm_skill_fe','llm_skill'),('llm_skill_fe','equal_mean'),('llm_skill_fe','coarse30'),
        ('llm_skill_fe','uniform'),
    ) if a in arms and b in arms]
    comparisons=defaults if comparisons is None else comparisons
    pairs = {a+'_vs_'+b:paired(rows,a,b) for a,b in comparisons}
    arm_results = {arm:metrics([r for r in rows if r['arm']==arm]) for arm in arms}
    for arm in arms:
        arm_results[arm]['mean_convergence_cost'] = mean(
            convergence_cost(r) for r in rows if r['arm'] == arm)
    evaluation = dict(stage=stage,identity=identity,arms=arm_results,paired=pairs)
    if stage == 'valid':
        evaluation['acceptance'] = acceptance(pairs['llm_skill_fe_vs_llm_fe'],min_coverage)
    csv_columns = ('case','arm','status','stop_step','C_cap','C_at_501','budget_converged','reference_eqfe',
                   'losing_FE','winner_FE','total_eqfe','convergence_cost','distinct_layouts','valid_prefixes','winner','error')
    temporary=folder/'results.csv.part'
    with temporary.open('w',encoding='utf-8-sig',newline='') as f:
        writer=DictWriter(f,fieldnames=csv_columns,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(dict(row, convergence_cost=convergence_cost(row)) for row in rows)
    temporary.replace(folder/'results.csv')
    lines = [f'# {stage} results','',
             '| Arm | Cases | Converged | Converged in 501 FE | Valid compliance | Mean actual equivalent FE | Mean convergence cost J | API attempts |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for arm,m in arm_results.items():
        lines.append(f"| {arm} | {m['cases']} | {m['converged']} | {m['budget_converged']} | "
                     f"{m['valid']} | {m['mean_eqfe']:.2f} | {m['mean_convergence_cost']:.2f} | {m['api_attempts']} |")
    lines += ['', '| Comparison | Valid pairs | Mean compliance gain (%) | Median (%) | >1% gain / loss | Budget convergence delta | Mean actual FE delta | Mean J delta |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,c in pairs.items():
        m = c['mean_gain_pct']
        avg = '—' if m is None else f'{m:+.4f}'
        med = '—' if m is None else f"{c['median_gain_pct']:+.4f}"
        lines.append(f"| {name} | {c['valid_pairs']} / {c['cases']} | {avg} | {med} | "
                     f"{c['better_gt1']} / {c['worse_gt1']} | {c['budget_converged_delta']:+d} | {c['mean_fe_delta']:+.2f} | {c['mean_convergence_cost_delta']:+.2f} |")
    if 'acceptance' in evaluation:
        gate=evaluation['acceptance']
        lines += ['', f"Validation gate: {'PASS' if gate['passed'] else 'FAIL'}", '']
        lines += [f'- {name}: {passed}' for name,passed in gate['checks'].items()]
    text_file(folder/'REPORT.md','\n'.join(lines)+'\n')
    dump(folder/'SUMMARY.json',evaluation)
    return evaluation
