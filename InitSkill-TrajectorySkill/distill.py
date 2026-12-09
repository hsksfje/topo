"""Extract same-case evidence, consolidate it, and render immutable Skill sections."""
from concurrent.futures import ThreadPoolExecutor
import json

from initskill.methods.report07_complete_v1.common import digest, dump, read, sha

SLOTS = ('reference_rules', 'layout_rules', 'feedback_rules')
JSON_A = """Transport format: return {"candidates":[{"lessons":[...]}]}. Each lesson
has exactly the keys "section", "condition", "action", "exception", "evidence",
and "counterexample". Section must be one of reference_rules, layout_rules,
feedback_rules. Evidence is a JSON string summarizing the compared trajectories,
observed location and actual metric differences. Other fields are strings.
Return an empty lessons array if no defensible lesson exists."""
JSON_B = """Transport format: the caller renders the complete Markdown verbatim
from the slots you return. Respond with {"candidates":[{...}]} and exactly
these three keys: reference_rules, layout_rules, feedback_rules. Each is an
array of objects with keys "text" (one rule in plain text) and "case_ids"
(at least two distinct supporting case IDs supplied under this same section).
Use an empty array for an unsupported section. Do not add a Markdown bullet
prefix to text."""
GROUP_PROMPT = """Consolidate overlapping same-section topology initialization lessons.
Keep materially different actions and scope boundaries, and preserve conflicting
evidence as exceptions. Use only supplied case IDs. Output at most 20 temporary
summaries per group as a whole; these will be merged again, not deployed. The
text can summarize the relevant comparison and should retain the observed
limitation. Do not invent a threshold or force every section to be populated."""


def text_file(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_text(value, encoding='utf-8')
    tmp.replace(path)


def json_text(value):
    return json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def teacher_result(api, out, label, system, payload, validate, model, budget):
    decision = api.request_candidates(out,label,payload,1,system,validate,budget=budget,
                                      model=model,retry_invalid=True,retry_budget=max(18000,budget))
    if decision['status'] != 'ok':
        raise RuntimeError(f'Teacher request {label} failed ({decision["status"]}); see request audit')
    return decision['recipes'][0]


def extraction(case, out, api, prompts, teacher):
    filename = out/'lessons'/f'{case["case_id"].split("/")[-1]}.json'
    fingerprint = digest(case)
    if filename.is_file():
        result = read(filename)
        if result['source_sha256'] != fingerprint:
            raise ValueError(f'Training record changed after extraction: {case["case_id"]}')
        return result
    trajectories = []
    for t in case['trajectories']:
        take = {k:t[k] for k in ('name','recipe','reference_weights','material_moved','density0',
                                  'error','seen_before_generation') if k in t}
        take['short_run_FE'] = t.get('prefix',{}).get('feedback')
        take['prefix_status'] = t.get('prefix',{}).get('status')
        take['offline_only'] = t['outcome']
        trajectories.append(take)
    valid = [t for t in trajectories if t['offline_only']['C_at_501'] is not None]
    if len({t['design'] for t in case['trajectories'] if 'design' in t
            and t['outcome']['C_at_501'] is not None}) < 2:
        result = dict(case_id=case['case_id'], source_sha256=fingerprint, status='insufficient_pairs', lessons=[])
    else:
        inputs = {k:case[k] for k in ('case_id','grid','loads','supports','volume_fraction',
                                   'reference_fields','coordinate_convention','anchor_reference')}
        inputs['trajectories'] = trajectories
        feedback_evidence = (any(t['name']=='llm' for t in valid) and
                             any(t['name']=='llm_fe' and t.get('seen_before_generation') for t in valid))

        def check(item):
            lessons = item['lessons']
            if not isinstance(lessons,list) or len(lessons)>2:
                raise ValueError('Expected zero to two lessons')
            fields = {'section','condition','action','exception','evidence','counterexample'}
            for lesson in lessons:
                if (set(lesson) != fields or lesson['section'] not in SLOTS
                        or any(not isinstance(v,str) or len(v)>950 for v in lesson.values())
                        or not all(lesson[k].strip() for k in ('condition','action','evidence'))
                        or lesson['section']=='feedback_rules' and not feedback_evidence):
                    raise ValueError('Invalid lesson or unavailable feedback evidence')
            return lessons

        system = prompts['extract'].replace('{{fixed_priors}}',prompts['priors'])
        system = system.replace('{{case_record}}','[The case record is in the user JSON.]')
        lesson = teacher_result(api,out,'extract_'+filename.stem,system+'\n'+JSON_A,inputs,
                                check,teacher,4500)
        result = dict(case_id=case['case_id'],source_sha256=fingerprint,status='ok',lessons=lesson)
    dump(filename,result)
    return result


def extract_cases(cases, out, api, prompts, teacher, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda c: extraction(c,out,api,prompts,teacher),cases))


def merge_cards(cards, out, api, prompts, teacher, *, final=False, label='final'):
    eligible = {slot:{case for c in cards if c['section']==slot for case in c['case_ids']}
                for slot in SLOTS}

    def check(item):
        if set(item) != set(SLOTS):
            raise ValueError('All three template sections are required')
        if any(not isinstance(item[key],list) for key in SLOTS):
            raise TypeError('Expected rule lists')
        if not final and sum(len(item[key]) for key in SLOTS)>20:
            raise ValueError('Too many rules returned')
        for slot, rules in item.items():
            for rule in rules:
                if (set(rule) != {'text','case_ids'} or not isinstance(rule['text'],str)
                        or not rule['text'].strip() or len(rule['text'])>1000
                        or any(v in rule['text'] for v in ('{{','```','\n'))
                        or not isinstance(rule['case_ids'],list)
                        or len(set(rule['case_ids'])) < (2 if final else 1)
                        or not set(rule['case_ids']) <= eligible[slot]):
                    raise ValueError('Rule evidence is missing or outside its supplied section')
        return item

    system = (prompts['merge'].replace('{{skill_template}}',prompts['skill'])
              .replace('{{train1000_lessons}}','[The evidence is in the user JSON.]') if final else GROUP_PROMPT)
    inputs = dict(lessons=cards)
    contract = JSON_B if final else JSON_B.replace('at least two distinct','one or more distinct')
    if prompts['language'] == 'zh':
        contract += '\n规则正文和中间经验请用中文，JSON 字段名保持原样。'
    return teacher_result(api,out,'merge_'+label,system+'\n'+contract,inputs,check,teacher,9000)


def render_skill(template, rules):
    for slot in SLOTS:
        token = '{{'+slot+'}}'
        if template.count(token) != 1:
            raise ValueError(f'Missing or duplicated Skill slot: {slot}')
        template = template.replace(token,'\n'.join('- '+r['text'].strip() for r in rules[slot]))
    if '{{' in template:
        raise ValueError('Unresolved template variable')
    return template


def merge_lessons(extracted, out, api, prompts, teacher):
    cards = [dict(lesson,case_ids=[r['case_id']]) for r in extracted for lesson in r['lessons']]
    if not cards:
        raise ValueError('No usable extracted lessons; review the training evidence')
    initial_count = len(cards)
    level = 0
    intermediates = []
    while len(cards) > 100:
        new = []
        for slot in SLOTS:
            same = [card for card in cards if card['section']==slot]
            for start in range(0,len(same),70):
                batch = same[start:start+70]
                if len(batch)<=20:
                    new.extend(batch)
                    continue
                grouped = merge_cards(batch,out,api,prompts,teacher,
                                      label=f'{level:02d}_{slot}_{start//70:03d}')
                new.extend(dict(rule,section=slot) for rule in grouped[slot])
        cards = new
        intermediates.append(len(cards))
        level += 1
    if not cards:
        raise ValueError('No evidence-supported rules survived consolidation')
    rules = merge_cards(cards,out,api,prompts,teacher,final=True)
    candidate = out/'skill'/'Skill.candidate.md'
    text_file(candidate,render_skill(prompts['skill'],rules))
    result = dict(path=str(candidate.relative_to(out)),sha256=sha(candidate),
                  train_cases=len(extracted),cases_with_lessons=sum(bool(r['lessons']) for r in extracted),
                  initial_lessons=initial_count,intermediate_counts=intermediates,rules=rules)
    dump(out/'skill'/'distillation.json',result)
    if not any(rules.values()):
        raise ValueError('Teacher produced no transferable rules; review skill/distillation.json')
    return result


def read_prompts(folder):
    files = dict(generate='generate.txt', extract='extract.txt', merge='merge.txt', revise='revise.txt', skill='Skill.template.md')
    prompts = {key:(folder/f).read_text(encoding='utf-8') for key,f in files.items()}
    marker = '## Fixed priors' if folder.name=='en' else '## 固定先验'
    prompts['priors'] = prompts['skill'].split(marker+'\n',1)[1].split('\n## ',1)[0].strip()
    prompts['language'] = folder.name
    return prompts
