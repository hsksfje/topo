"""All-case capped OC updates, separate from FE costs and terminal quality."""
from math import isfinite
from statistics import mean


def terminal(row):
    value = row.get('C_cap', row.get('Ccap'))
    return value if isinstance(value, (int, float)) and isfinite(value) and value > 0 else None


def steps(row, cap=500):
    n = row.get('stop_step')
    if row['status'] == 'converged':
        if not isinstance(n, int) or not 0 <= n <= cap:
            raise ValueError(f'Invalid converged step: {n}')
        return n
    return cap


def score(rows, uniform, cap):
    a, b = ({row['case']:row for row in group} for group in (rows, uniform))
    if not a or a.keys() != b.keys() or len(a) != len(rows) or len(b) != len(uniform):
        raise ValueError('Scoring requires matched intact case lists')
    pairs = [(x,b[key]) for key,x in a.items()]
    ca = [x for x,y in pairs if x['status'] == 'converged']
    finals = [(x,y) for x,y in pairs if x['status'] == y['status'] == 'converged'
              and terminal(x) is not None and terminal(y) is not None]
    allocations = [steps(x,cap)-steps(y,cap) for x,y in pairs]
    return dict(cases=len(a), mean_T=mean(steps(x,cap) for x,y in pairs),
                mean_delta_T=mean(allocations), cap=cap,
                mean_true_steps=mean(x['stop_step'] for x in ca) if ca else None,
                fewer_steps=sum(x['stop_step'] < y['stop_step'] for x,y in finals),
                converged=len(ca), valid_endpoints=sum(terminal(x) is not None for x,y in pairs),
                paired_converged=len(finals),
                final_compliance_pct=(100*mean(terminal(x)/terminal(y)-1 for x,y in finals)
                                      if finals else None),
                recovered=sum(x['status']=='converged' and y['status']!='converged' for x,y in pairs),
                lost=sum(x['status']!='converged' and y['status']=='converged' for x,y in pairs),
                failed=sum(x['status'] not in ('converged','censored') for x,y in pairs),
                budget_converged=sum(x['budget_converged'] for x,y in pairs),
                C501_pct=(100*mean(v) if (v:=[x['C_at_501']/y['C_at_501']-1 for x,y in pairs
                              if x.get('C_at_501') and y.get('C_at_501')]) else None),
                mean_eqfe=mean(x['total_eqfe'] for x,y in pairs),
                logical_requests=sum(len(x.get('requests',[])) for x,y in pairs),
                api_attempts=sum(q.get('attempts',0) for x,y in pairs for q in x.get('requests',[])))


def gate(candidate, uniform, parent, cap):
    a, u, p = (score(group,uniform,cap) for group in (candidate,uniform,parent))
    final = a['final_compliance_pct']
    eps = 1e-9
    checks = dict(
        convergence=a['converged'] >= max(u['converged'],p['converged']),
        paired_coverage=a['paired_converged'] >= p['paired_converged'],
        final_compliance=final is not None and final <= eps,
        faster_than_uniform=a['mean_delta_T'] < 0,
        fewer_step_wins=a['fewer_steps'] >= p['fewer_steps'],
        improves_parent=(a['mean_T'] < p['mean_T'] or
                         (a['mean_T'] == p['mean_T'] and a['fewer_steps'] > p['fewer_steps'])),
    )
    return dict(passed=all(checks.values()), checks=checks, candidate=a, uniform=u, parent=p)
