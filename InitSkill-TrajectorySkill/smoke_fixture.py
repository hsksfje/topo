"""Offline API fixture. FE and OC run through the real numerical worker pool."""
from initskill.methods.report07_complete_v1.common import dump, read


class DryAPI:
    def request_candidates(self, case, label, inputs, count, guidance, validate_item, **kwargs):
        directory = case/'requests'/label
        request = dict(system=guidance, user=inputs)
        first = directory/'request.json'
        if first.is_file() and read(first) != request:
            raise ValueError('Fixture request changed')
        dump(first, request)
        if label.startswith('lessons_'):
            value = {'lessons': [
                dict(section=section, rule=dict(condition=f'Visible support for {section}',
                                                action='retain the local path', exception='skip if unsupported'),
                     evidence_note='Offline convergence and C501 are recorded here.',
                     support_ids=inputs['eligible_case_ids'][section], counterexample_ids=[])
                for section, ids in inputs['eligible_case_ids'].items() if ids
            ]}
        elif label == 'version_patch':
            metadata = {k: inputs[k] for k in ('round', 'parent_version', 'parent_sha256')}
            sections = sorted({rule['section'] for rule in inputs['candidate_rules']})
            ops = []
            for index, section in enumerate(sections, 1):
                existing = inputs['current_rules'][section]
                ids = inputs['eligible_case_ids'][section]
                ops.append(dict(op='replace' if existing else 'append', section=section,
                                rule_id=(existing[0]['id'] if existing else
                                         inputs['new_rule_id_prefix'] + str(index)),
                                rule=dict(condition=(f'FE feedback at {metadata["round"]}'
                                                     if section == 'feedback_revision'
                                                     else f'Visible support for {section} at {metadata["round"]}'),
                                          action='retain the local path', exception='skip if unsupported'),
                                reason='Exercise atomic multi-rule updates.',
                                expected_behavior='Fixture only', support_ids=ids, counterexample_ids=[]))
            value = dict(**metadata, operations=ops)
        else:
            refs = list(inputs['reference_fields'])
            slot = inputs['candidate_slot']
            previous = inputs['previous_trials']
            if [p['index'] for p in previous] != list(range(1, slot)):
                raise ValueError('Incorrect candidate feedback order')
            if '/test/' in case.as_posix() and label.startswith(('llm/', 'llm_skill/')):
                if any('prefix' in p for p in previous):
                    raise ValueError('FE leaked into the blind arm')
            elif any('prefix' not in p for p in previous):
                raise ValueError('Feedback arm is missing FE status')
            value = dict(base=refs[1 if slot == 1 else 0], strength='weak', regions=[
                dict(source=refs[0 if slot == 1 else 1], box=[.05, .18, .44 if slot == 2 else .75, .88],
                     weight=.3)], links=[], patches=[], reason='Offline test fixture')
        result = dict(status='ok', recipes=[validate_item(value)], attempts=0, seconds=0.,
                      input_tokens=0, output_tokens=0, billed_attempts=0, errors=[])
        dump(directory/'decision.json', result)
        return result

    def close(self):
        pass
