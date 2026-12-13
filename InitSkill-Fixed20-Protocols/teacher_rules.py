"""Parse teacher rules, keep verified drafts, and repair rejected entries."""
import json

from initskill.methods.report07_complete_v1.common import digest, dump, read

PARTS = ('condition', 'action', 'exception')


def render_text(rule):
    if not isinstance(rule, dict) or set(rule) != set(PARTS):
        raise ValueError('rule requires condition, action, and exception')
    values = [rule[k] for k in PARTS]
    if any(not isinstance(v, str) or not v.strip()
           or any(mark in v for mark in ('→', '\n', '\r', '{{', '```')) for v in values):
        raise ValueError('Each rule field must be nonempty plain text without arrows')
    return ' → '.join(v.strip() for v in values)


def partition(items, check, *, legacy=False):
    if not isinstance(items, list):
        raise ValueError('Expected a lessons list')
    accepted, rejected = {}, []
    for index, item in enumerate(items, 1):
        try:
            accepted[index] = check(item, legacy=legacy)
        except (ValueError, KeyError, TypeError) as exc:
            rejected.append(dict(index=index, item=item, error=str(exc)))
    return dict(accepted=accepted, rejected=rejected)


def legacy_response(branch, payload, model, check):
    """Read only a schema-5 extract request for the same exact evidence."""
    file = branch/'request.json'
    if not file.is_file():
        return None
    request = read(file)
    try:
        if request['model'] != model or digest(json.loads(request['messages'][1]['content'])) != digest(payload):
            return None
    except (TypeError, ValueError, KeyError, IndexError):
        return None

    def from_decision(folder):
        file = folder/'decision.json'
        if file.is_file():
            decision = read(file)
            if decision['status'] == 'ok' and decision['identity'] == digest(request):
                lessons, = decision['recipes']
                return partition(lessons, check, legacy=True)
        return None

    attempts = []
    for folder in (branch, *sorted(branch.glob('retry_*'))):
        saved = from_decision(folder)
        if saved is not None:
            return saved, str(folder/'decision.json')
        for raw_path in sorted(folder.glob('attempt_*/response.json')):
            try:
                raw = read(raw_path)
                choice, = raw['choices']
                if raw['model'] != model or choice['finish_reason'] != 'stop':
                    continue
                candidate, = json.loads(choice['message']['content'])['candidates']
                parsed = partition(candidate['lessons'], check, legacy=True)
                if parsed['accepted'] or parsed['rejected']:
                    attempts.append((parsed, str(raw_path)))
            except (ValueError, KeyError, TypeError):
                continue
    return max(attempts, key=lambda x: (len(x[0]['accepted']), -len(x[0]['rejected'])), default=None)


def repair_lessons(api, folder, label, prompt, model, payload, allowed, check, initial):
    first, source = initial
    accepted = {int(index): rule for index, rule in first['accepted'].items()}
    rejected = first['rejected']
    audit = dict(source=source, initial_errors=rejected)

    if rejected:
        ids = sorted({i for entry in rejected for k in ('support_ids', 'counterexample_ids')
                      for i in (entry['item'].get(k) if isinstance(entry['item'], dict)
                                and isinstance(entry['item'].get(k), list) else [])
                      if isinstance(i, str)})
        rollouts = [r for r in payload.get('paired_rollouts', []) if r['case_id'] in ids]
        outcomes = {i: outcome for i, outcome in payload.get('paired_outcomes', {}).items() if i in ids}
        repair_payload = dict(task='repair_only', phase=payload['phase'], rejected=rejected,
                              eligible_case_ids={k: sorted(v) for k, v in allowed.items()},
                              paired_rollouts=rollouts, paired_outcomes=outcomes)
        expected = {r['index'] for r in rejected}

        def validate(item):
            repairs = item['repairs']
            if not isinstance(repairs, list):
                raise ValueError('Expected a repairs list')
            fixed, remaining, seen = {}, [], set()
            for repair in repairs:
                if (not isinstance(repair, dict) or set(repair) != {'index', 'lesson'}
                        or type(repair['index']) is not int or repair['index'] not in expected
                        or repair['index'] in seen):
                    raise ValueError('Each repair must target a distinct rejected index')
                index = repair['index']
                seen.add(index)
                try:
                    fixed[index] = check(repair['lesson'])
                except (ValueError, KeyError, TypeError) as exc:
                    remaining.append(dict(index=index, error=str(exc)))
            remaining.extend(dict(index=i, error='omitted by repair') for i in sorted(expected - seen))
            return dict(accepted=fixed, rejected=remaining)

        repair_label = f'{label}_repair'
        decision = api.request_candidates(folder, repair_label, repair_payload, 1, prompt, validate,
                                          model=model, budget=6000, retry_invalid=True)
        if decision['status'] == 'ok':
            result, = decision['recipes']
            accepted.update({int(index): rule for index, rule in result['accepted'].items()})
            audit['remaining_errors'] = result['rejected']
        elif decision['status'] in ('invalid_candidate', 'invalid_envelope', 'truncated'):
            audit['remaining_errors'] = rejected
            audit['repair_failure'] = decision['status']
        else:
            raise RuntimeError(f'Teacher request {repair_label} failed ({decision["status"]}); see request audit')

    audit['accepted_count'] = len(accepted)
    dump(folder/'batch_audit'/f'{label}.json', audit)
    return [accepted[i] for i in sorted(accepted)]
