"""Pure contracts and the frozen report-07 convergence/paired metric protocol."""
import math
import operator

METHODS = ('U', 'PG1', 'PG2', 'PG3', 'H4_B020', 'MIX_PG2_H9')
FEATURES = ('volume_fraction', 'load_nodes', 'support_nodes',
            'load_support_nearest', 'support_diameter', 'force_horizontal_share',
            'normalized_net_moment_abs')
OPS = dict(lt=operator.lt, le=operator.le, gt=operator.gt, ge=operator.ge, eq=operator.eq)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def converged(history, target):
    """W updates, W+1 compliances; volume checked explicitly at every tail step."""
    if len(history) < 11 or history[-1]['step'] < 60:
        return False
    tail = history[-10:]
    if any(not finite(r.get(k)) for r in tail for k in
           ('max_design_change', 'relative_compliance_change', 'volume', 'residual')):
        return False
    cs = [r['compliance'] for r in history[-11:]]
    relative = [abs(history[s]['compliance']-history[s-1]['compliance'])/max(abs(history[s-1]['compliance']), 1e-30)
                for s in range(len(history)-10, len(history))]
    return (max(relative) <= 1e-4 and all(0 <= r['max_design_change'] <= .01
                and abs(r['volume']-target) <= 1e-8
                and 0 <= r['residual'] < 1e-6 for r in tail)
            and (max(cs)-min(cs))/max(abs(cs[-1]), 1e-30) <= 5e-4)


def metrics(history, target, cap=500):
    if not history or any(r.get('step') != i for i, r in enumerate(history)):
        raise ValueError('History must start at zero and contain every integer step')
    if any(not finite(r.get('compliance')) or r['compliance'] <= 0 for r in history):
        raise ValueError('Invalid compliance')
    if any(not finite(r.get('volume')) or abs(r['volume']-target) > 1e-8
           or not finite(r.get('residual')) or not 0 <= r['residual'] < 1e-6 for r in history):
        raise ValueError('Physical volume/residual protocol mismatch')
    for t in range(60, min(cap, len(history)-1)+1):
        # Verify the stored relative changes rather than trusting a stopping flag.
        for s in range(t-9, t+1):
            expected = abs(history[s]['compliance']/history[s-1]['compliance']-1)
            if not finite(history[s].get('relative_compliance_change')) or abs(expected-history[s]['relative_compliance_change']) > 1e-8:
                raise ValueError('Relative compliance change inconsistent with history')
        if converged(history[:t+1], target):
            return dict(status='converged', Nconv=t, Cfinal=history[t]['compliance'],
                        stop_step=t, Ccap=history[t]['compliance'],
                        C50=history[50]['compliance'])
    if len(history) <= cap:
        raise ValueError('Stopped before cap without certified convergence')
    return dict(status='censored', Nconv=None, Cfinal=None, stop_step=cap,
                Ccap=history[cap]['compliance'], C50=history[50]['compliance'])


def pair(candidate, baseline):
    both = candidate['status'] == baseline['status'] == 'converged'
    dn = baseline['Nconv']-candidate['Nconv'] if both else None
    gc = 100*(1-candidate['Cfinal']/baseline['Cfinal']) if both else None
    label = 'unpaired'
    if both:
        label = ('A' if dn > 0 and gc > 0 else 'B' if dn > 0 and gc < 0 else
                 'C' if dn < 0 and gc > 0 else 'D' if dn < 0 and gc < 0 else 'tie')
    return dict(both_converged=both, delta_Nconv=dn, gain_Cfinal_pct=gc,
                quadrant=label, double_win=both and dn > 0 and gc > 0,
                marked_double_win=both and dn >= 5 and gc > 1,
                quality_regression=both and gc < -1,
                speed_regression=both and dn <= -5,
                lost_convergence=baseline['status'] == 'converged' and candidate['status'] != 'converged')


def matches(rule, features):
    return all(OPS[c['op']](features[c['feature']], c['value']) for c in rule['when']['all'])


def validate_rules(proposal, evidence):
    """Strict P0 subset of the report's schema, plus executable citation checking.

    The program owns status. Three matching, same-action genuine double wins
    are required for train_supported; no pilot rule can become validated.
    """
    if not isinstance(proposal, dict) or set(proposal) != {'schema_version', 'rules'} or proposal['schema_version'] != 'initialization-skill-proposal-v1':
        raise ValueError('Invalid rule envelope')
    rules = proposal['rules']
    if not isinstance(rules, list) or len(rules) > 5:
        raise ValueError('At most five rules')
    seen, validated, audit = set(), [], []
    for r in rules:
        if not isinstance(r, dict) or set(r) != {'id', 'when', 'do', 'avoid', 'evidence', 'status'}:
            raise ValueError('Invalid card fields')
        import re
        if not isinstance(r['id'], str) or not re.fullmatch(r'R_[A-Za-z0-9_]+', r['id']) or r['id'] in seen:
            raise ValueError('Invalid/duplicate rule id')
        seen.add(r['id'])
        if not isinstance(r['when'], dict) or set(r['when']) != {'protocol', 'all'} or r['when']['protocol'] != 'P0':
            raise ValueError('Pilot only supports P0')
        conditions = r['when']['all']
        if not isinstance(conditions, list) or not 1 <= len(conditions) <= 4:
            raise ValueError('One to four conditions required')
        for c in conditions:
            if not isinstance(c, dict) or set(c) != {'feature', 'op', 'value'} or c['feature'] not in FEATURES or c['op'] not in OPS or not finite(c['value']):
                raise ValueError('Forbidden feature/operator/value')
        if r['do'] not in [dict(action='select_fixed', method=m, parameters={}) for m in METHODS]:
            raise ValueError('Action outside fixed-method whitelist')
        if not isinstance(r['avoid'], list) or not r['avoid'] or any(not isinstance(s, str) or not s.strip() for s in r['avoid']):
            raise ValueError('Avoid conditions required')
        refs = r['evidence']
        if not isinstance(refs, dict) or set(refs) != {'support_ids', 'counterexample_ids'}:
            raise ValueError('Invalid reference fields')
        for kind, ids in refs.items():
            if not isinstance(ids, list) or any(not isinstance(i, str) for i in ids) or len(ids) != len(set(ids)):
                raise ValueError('Invalid reference list')
            for i in ids:
                if i not in evidence or evidence[i]['role'] != 'distill':
                    raise ValueError('Unknown or non-training reference')
                if evidence[i]['method'] != r['do']['method']:
                    raise ValueError('Evidence method differs from action')
                if kind == 'support_ids' and (not evidence[i]['comparison']['double_win'] or not matches(r, evidence[i]['features'])):
                    raise ValueError('Support must be a matching genuine double win')
                if kind == 'counterexample_ids' and evidence[i]['comparison']['double_win']:
                    raise ValueError('Positive example mislabeled as counterexample')
        if r['status'] not in ('hypothesis', 'train_supported'):
            raise ValueError('LLM cannot validate/reject/retire a rule')
        groups = {evidence[i]['group_id'] for i in refs['support_ids']}
        status = 'train_supported' if len(groups) >= 3 else 'hypothesis'
        if status == 'train_supported' and not refs['counterexample_ids']:
            status = 'hypothesis'
        audit.append(dict(id=r['id'], requested_status=r['status'], program_status=status))
        validated.append(dict(r, status=status))
    return dict(schema_version=proposal['schema_version'], rules=validated), audit
