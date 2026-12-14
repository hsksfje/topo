"""Paired ablations of the frozen, three-rule C04 feedback experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
from functools import partial
import json
from math import isfinite
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import shutil
from statistics import mean
from threading import Semaphore
from zipfile import ZipFile

from run_id300 import (Ark, CAP, MODEL, PREFIX, ROOT, DryProposals, compare_arms,
                       dump, path, read, rows, sha, unpack, workers_available)
from locking import LOCK_EX, LOCK_NB, atomic_replace, flock
from skill_experiment import load_skill, match_rules

BUNDLE = ROOT/'data'/'c04'
FACTORIAL = {'B': (False, True), 'C': (True, False), 'D': (False, False)}
DROPS = {'drop_near': 0, 'drop_far': 1, 'drop_low_volume': 2}
REPLAYS = ('first', 'first_two', 'C0', 'C10', 'C20')
EVIDENCE = ('teacher_examples', 'teacher_aggregates')
ROLE = 'generic_revision'
COMMANDS = ('verify', 'smoke', 'replay', 'rules-only', 'factorial', 'drop-rules',
            'evidence', 'roles', 'all')
PROMPT = ROOT/'trajectory_v1_teacher.md'
GENERIC = '这是同一工况的后续候选。结合可用的先前配方和真实FE诊断，提出新的第0步初态。保留连续主承载带，给出有实际布局差异的方案。只使用reference_fields。'


def bundle_manifest():
    manifest = read(BUNDLE/'MANIFEST.json')
    expected = [r['source_task_id'] for r in rows(ROOT/'data/test_id300.jsonl')]
    if manifest['cases'] != expected or len(expected) != 300:
        raise ValueError('C04 seed and ID300 manifest differ')
    for name, digest in manifest['sha256'].items():
        if Path(name).name != name or sha(BUNDLE/name) != digest:
            raise ValueError(f'C04 bundle mismatch: {name}')
    original = read(BUNDLE/'ORIGINAL_CONFIG.json')
    if (original['data'] != read(ROOT/'data/manifest.json') or original['model'] != MODEL
            or original['cap'] != CAP or original['prefix'] != PREFIX
            or original['reasoning'] != 'low'
            or original['frozen_skill_sha256'] != read(BUNDLE/'FROZEN.json')['skill_sha256']):
        raise ValueError('C04 frozen-run provenance mismatch')
    if (original['data']['manifest_sha256'] != sha(ROOT/'data/test_id300.jsonl')
            or original['data']['physical_zip_sha256'] != sha(ROOT/'data/physical.zip')):
        raise ValueError('C04 physical input digest mismatch')
    for file in ('fusion.py','numerics.py','skill_experiment.py'):
        if original['code'][file] != sha(ROOT/file):
            raise ValueError(f'C04 numerical or rule-matching source changed: {file}')
    return manifest


def seed_cases(out, manifest, ids):
    missing = {key for key in ids if not (out/'cases'/key/'SEED_READY.json').is_file()}
    for name in sorted(manifest['sha256']):
        if not name.startswith('seed_'):
            continue
        imported = set()
        with ZipFile(BUNDLE/name) as archive:
            for member in archive.infolist():
                parts = PurePosixPath(member.filename).parts
                if not parts or parts[0] not in missing:
                    continue
                if (member.is_dir() or '..' in parts or '\\' in member.filename
                        or ':' in member.filename):
                    raise ValueError('Unexpected seed archive path')
                target = out/'cases'/Path(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix('.part')
                with archive.open(member) as source, temporary.open('wb') as dest:
                    shutil.copyfileobj(source,dest)
                atomic_replace(temporary,target)
                imported.add(parts[0])
        for key in imported:
            case = out/'cases'/key
            record = read(case/'feedback'/'result.json')
            candidates = record['candidates']
            if record['case'] != 'test_id/'+key or len(candidates) != 3:
                raise ValueError(f'Bad replay record: {key}')
            for candidate in candidates:
                if candidate['prefix'] != read(case/'paths'/candidate['design']/'prefix.json'):
                    raise ValueError(f'Bad replay prefix: {key}')
            dump(case/'SEED_READY.json',dict(shard_sha256=manifest['sha256'][name]))
        missing -= imported
    if missing:
        raise ValueError(f'Missing C04 cases: {sorted(missing)[:5]}')


def span(case, arm):
    return case/'ab'/arm/'feedback'/'result.json'


def score(row, case, arm, candidates, winner, solved, reference_eqfe, requests):
    selected = winner['design']
    losers = {c['design']:c['prefix']['total_FE'] for c in candidates
              if c.get('design') and c['design'] != selected}
    losing_fe = sum(losers.values())
    offset = reference_eqfe + losing_fe
    budget = [entry['compliance'] for entry in solved['history'] if offset+entry['fe'] <= 501]
    total = offset + solved['total_FE']
    good = solved['status'] in ('converged','censored')
    dump(span(case,arm),dict(case=row['task_key'],arm=arm,status=solved['status'],
         winner=winner['index'], candidates=candidates, distinct_layouts=len(losers)+1,
         C_cap=solved['C500'], C_at_501=budget[-1] if good and budget else None,
         budget_converged=solved['status']=='converged' and total<=501,
         stop_step=solved['stop_step'], total_eqfe=total, requests=requests,
         selected_path=selected, error=solved['error']))


def run_replays(row, data, case, original, cpu):
    candidates = original['candidates']
    valid = [c for c in candidates if c['prefix']['status'] == 'valid']
    selections = {}
    for arm in REPLAYS:
        if span(case,arm).is_file():
            continue
        pool = candidates[:1] if arm == 'first' else candidates[:2] if arm == 'first_two' else candidates
        eligible = [c for c in valid if c in pool]
        metric = 'C30' if arm in ('first','first_two') else arm
        if not eligible:
            raise ValueError(f'No historical candidate for {row["task_key"]} {arm}')
        winner = min(eligible, key=lambda c:(c['prefix']['feedback'][metric],c['index']))
        selections[arm] = (pool,winner)
    designs = {c['design'] for _,c in selections.values()}
    jobs = {design:cpu.submit(path,row,data,case,design,CAP) for design in designs}
    for arm,(pool,winner) in selections.items():
        score(row,case,arm,pool,winner,jobs[winner['design']].result(),
              original['reference_eqfe'],[dict(req,reused=True) for req in original['requests'][:len(pool)]])


def teacher_variants(out, api, frozen):
    source = read(BUNDLE/'TEACHER_EVIDENCE.json')
    audit = read(BUNDLE/'DATA_AUDIT.json')['checks']
    if set(audit) != {'evidence','dev'} or not all(all(group.values()) for group in audit.values()):
        raise ValueError('Historical C04 evidence directions failed')
    prompt = PROMPT.read_text(encoding='utf-8')
    prompt = prompt.replace('输入包含每组全量汇总和覆盖统计分布的代表案例。',
                            '输入包含每组全量汇总。若有 examples，也利用里面的代表案例。')
    prompt = prompt.replace('每条证据选择同组 examples 中 2 至 3 个真实且不同的 case ID，覆盖支持和限制。',
                            '每条 evidence 只填写对应 rule_slots 的 evidence_group 名称，数组内恰好一个值。')
    rules = {}
    for arm in EVIDENCE:
        payload = dict(source)
        if arm == 'teacher_aggregates':
            payload.pop('examples')
        folder = out/'teacher'/arm
        if (folder/'Skill.json').is_file():
            rules[arm] = read(folder/'Skill.json')
            continue
        def validate(item):
            entries = item.get('rules') if isinstance(item,dict) else None
            if not isinstance(entries,list) or len(entries) != len(payload['rule_slots']):
                raise ValueError('Expected the three rule slots')
            for entry, slot in zip(entries,payload['rule_slots']):
                keys = ('feature','op','threshold')
                if (not isinstance(entry,dict) or set(entry) != {*keys,'advice','evidence'}
                        or any(entry[key] != slot[key] for key in keys)
                        or entry['evidence'] != [slot['evidence_group']]):
                    raise ValueError('Rule slot or evidence group mismatch')
                advice = entry['advice']
                if (not isinstance(advice,str) or not 20 <= len(advice) <= 250
                        or any(word in advice for word in ('C501','最终柔度','终局','收敛步数','Uniform'))):
                    raise ValueError('Invalid deployed advice')
            return json.dumps(entries,ensure_ascii=False)
        reply = api.request_candidates(folder,'distill',payload,1,prompt,validate,
                                       budget=7500,strict_distinct=True)
        if reply['status'] != 'ok':
            raise ValueError(f'Teacher {arm}: {reply["status"]} {reply["errors"]}')
        rules[arm] = dict(guidance=frozen['guidance'],rules=json.loads(reply['recipes'][0]))
        dump(folder/'Skill.json',rules[arm])
    return rules


def run_case(row, *, data, out, cpu, api, slots, arms, frozen, teachers):
    key = row['source_task_id']
    case = out/'cases'/key
    original = read(case/'feedback'/'result.json')
    if set(arms) & set(REPLAYS):
        run_replays(row,data,case,original,cpu)
    anchor = original['candidates'][0], original['requests'][0]
    for arm in arms:
        if arm in REPLAYS or span(case,arm).is_file():
            continue
        feedback = True
        skill = frozen
        if arm in FACTORIAL:
            use_rules,feedback = FACTORIAL[arm]
            if not use_rules:
                skill = dict(frozen,rules=[])
        elif arm in DROPS:
            removed = frozen['rules'][DROPS[arm]]
            features = read(case/'references'/'reference.json')['payload']
            if not match_rules(features,[removed])[1]:
                dump(span(case,arm),dict(original, requests=[dict(r,reused=True) for r in original['requests']]))
                continue
            skill = dict(frozen,rules=[r for r in frozen['rules'] if r != removed])
        elif arm in EVIDENCE:
            skill = teachers[arm]
        elif arm == ROLE:
            skill = dict(frozen,guidance={**frozen['guidance'],
                                          'revision_2':GENERIC,'revision_3':GENERIC})
        compare_arms(row,data,out,('feedback',),cpu,api,slots,CAP,skill,
                     variant=arm,anchor=anchor,feedback_visible=feedback)


def capped(result):
    return result['stop_step'] if result['status']=='converged' else CAP


def pct(left,right,field,terminal=False):
    if terminal and (left['status'],right['status']) != ('converged','converged'):
        return None
    a,b = left.get(field),right.get(field)
    if all(isinstance(v,(int,float)) and isfinite(v) and v>0 for v in (a,b)):
        return 100*(a/b-1)
    return None


def avg(values):
    numbers = [v for v in values if v is not None]
    return mean(numbers) if numbers else None


def summarize(out, selected, uniform):
    records = []
    aggregates = {}
    table = {}
    originals = {r['source_task_id']:read(out/'cases'/r['source_task_id']/'feedback'/'result.json')
                 for r in selected}
    options = ('Uniform','A',*FACTORIAL,*REPLAYS,*DROPS,*EVIDENCE,ROLE)
    for arm in options:
        group = []
        table[arm] = {}
        for row in selected:
            key = row['source_task_id']
            case = out/'cases'/key
            original = originals[key]
            file = span(case,arm)
            if arm == 'Uniform':
                result = uniform[key]
            elif arm == 'A':
                result = original
            elif file.is_file():
                result = read(file)
            else:
                continue
            u = uniform[key]
            requests = result.get('requests',[])
            archived = arm in ('A','Uniform')
            c501 = pct(result,u,'C_at_501')
            terminal = pct(result,u,'C_cap',terminal=True)
            winner = result.get('winner')
            candidates = result.get('candidates',[])
            leading_slower = None
            if winner is not None and winner>1:
                c1 = candidates[0]
                cw = next(c for c in candidates if c['index']==winner)
                if cw['prefix']['C30'] < c1['prefix']['C30']:
                    first_path = case/'paths'/c1['design']/'final_500.json'
                    if first_path.is_file():
                        leading_slower = capped(result)>capped(read(first_path))
            entry = dict(case=key,arm=arm,status=result['status'],T500=capped(result),
                         delta_T500_vs_uniform=capped(result)-capped(u),
                         delta_T500_vs_A=capped(result)-capped(original),
                         C501_pct_vs_uniform=c501,terminal_pct_vs_uniform=terminal,
                         strictly_faster=(result['status']==u['status']=='converged'
                                          and capped(result)<capped(u)),
                         budget_converged=bool(result.get('budget_converged')),
                         total_eqfe=result.get('total_eqfe'),winner=winner,
                         distinct_layouts=result.get('distinct_layouts'),
                         C30_leader_slower_than_first=leading_slower,
                         logical_requests=len(requests), actual_attempts=0 if archived else
                         sum(r['attempts'] for r in requests if not r.get('reused')))
            group.append(entry)
            table[arm][key] = entry
        if not group:
            continue
        records.extend(group)
        fields = ('T500','delta_T500_vs_uniform','delta_T500_vs_A','C501_pct_vs_uniform',
                  'terminal_pct_vs_uniform','total_eqfe','distinct_layouts')
        aggregates[arm] = dict(cases=len(group),expected=len(selected),
                               **{f'mean_{f}':avg(g[f] for g in group) for f in fields},
                               C501_pairs=sum(g['C501_pct_vs_uniform'] is not None for g in group),
                               terminal_pairs=sum(g['terminal_pct_vs_uniform'] is not None for g in group),
                               true_converged=sum(g['status']=='converged' for g in group),
                               strictly_faster=sum(g['strictly_faster'] for g in group),
                               budget_converged=sum(g['budget_converged'] for g in group),
                               failed=sum(g['status'] not in ('converged','censored') for g in group),
                               wins_by_slot={i:sum(g['winner']==i for g in group) for i in (1,2,3)},
                               C30_reversals=sum(g['C30_leader_slower_than_first'] is True for g in group),
                               C30_reversal_pairs=sum(g['C30_leader_slower_than_first'] is not None for g in group),
                               logical_requests=sum(g['logical_requests'] for g in group),
                               actual_attempts=sum(g['actual_attempts'] for g in group))
    pairs = {}
    for left,right in (('B','A'),('C','A'),('D','C'),('D','B'),
                       ('teacher_aggregates','teacher_examples')):
        common = table[left].keys() & table[right].keys()
        if common:
            pairs[f'{left}-{right}'] = dict(cases=len(common),mean_delta_T500=avg(
                table[left][key]['T500']-table[right][key]['T500'] for key in sorted(common)))
    dump(out/'SUMMARY.json',dict(arms=aggregates,paired=pairs))
    temporary = out/'results.tmp'
    with temporary.open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    atomic_replace(temporary,out/'results.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=COMMANDS)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--env-file',type=Path,default=ROOT/'.env.zj')
    parser.add_argument('--workers',type=int,default=workers_available())
    parser.add_argument('--api-workers',type=int,default=24)
    parser.add_argument('--api-interval',type=float,default=1.)
    parser.add_argument('--limit',type=int,choices=range(1,301),metavar='N')
    args = parser.parse_args()
    if (min(args.workers,args.api_workers)<1 or not isfinite(args.api_interval)
            or args.api_interval<0 or (os.name=='nt' and args.workers>61)):
        parser.error('Invalid worker count or API interval (Windows maximum: 61 CPU workers)')
    manifest = bundle_manifest()
    if args.command == 'verify':
        print('C04 bundle and ID300 manifest verified',flush=True)
        return
    smoke = args.command=='smoke'
    out = (args.out or ROOT/'runs'/('smoke_c04' if smoke else 'c04')).resolve()
    out.mkdir(parents=True,exist_ok=True)
    plan = {'smoke':(REPLAYS,('B','C','D')),
            'replay':(REPLAYS,), 'rules-only':(('B',),), 'factorial':(('B','C','D'),),
            'drop-rules':(tuple(DROPS),), 'evidence':(EVIDENCE,), 'roles':((ROLE,),),
            'all':(REPLAYS,('B','C','D'),tuple(DROPS),EVIDENCE,(ROLE,))}
    data = out/'data'
    uniform = read(BUNDLE/'uniform.json')
    frozen = load_skill(BUNDLE/'Skill.json')
    real_api = args.command not in ('smoke','replay')
    with (out/'RUN.lock').open('a+') as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        identity = dict(seed=sha(BUNDLE/'MANIFEST.json'),model='fixture' if smoke else MODEL,
                        source={f:sha(ROOT/f) for f in
                                ('c04_ablation.py','run_id300.py','numerics.py','provider.py',
                                 'fusion.py','skill_experiment.py','trajectory_v1_teacher.md')})
        config = out/'CONFIG.json'
        if config.is_file() and read(config)!=identity:
            parser.error('Output identity changed. Use a new --out.')
        dump(config,identity)
        full,_ = unpack(data)
        selected = full[:args.limit or (2 if smoke else len(full))]
        seed_cases(out,manifest,[r['source_task_id'] for r in selected])
        api = Ark(args.env_file,args.api_interval) if real_api else DryProposals() if smoke else None
        try:
            slots = Semaphore(args.api_workers)
            coordinators = max(2*args.workers,2*args.api_workers)
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as cpu:
                with ThreadPoolExecutor(max_workers=coordinators) as cases:
                    for arms in plan[args.command]:
                        teachers = teacher_variants(out,api,frozen) if arms==EVIDENCE else {}
                        task = partial(run_case,data=data,out=out,cpu=cpu,api=api,slots=slots,
                                       arms=arms,frozen=frozen,teachers=teachers)
                        pending = [cases.submit(task,row) for row in selected]
                        for done,result in enumerate(as_completed(pending),1):
                            result.result()
                            if done%25==0 or done==len(selected):
                                print(f'{arms} {done}/{len(selected)}',flush=True)
                                summarize(out,selected,uniform)
        finally:
            if real_api:
                api.close()
    print(f'Results: {out / "SUMMARY.json"}',flush=True)


if __name__=='__main__':
    multiprocessing.freeze_support()
    main()
