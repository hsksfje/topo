"""Portable, CPU-parallel META64 ID300 multireference comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import csv
from functools import partial
import multiprocessing
import os
from pathlib import Path, PurePosixPath
from statistics import mean
import sys
from threading import Semaphore
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
# Sparse factorizations run concurrently in separate processes.
for env_var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[env_var]='1'

from initskill.methods.report07_complete_v1.common import MODEL, dump, read, rows, sha
from initial_feedback import initial_probe
from locking import LOCK_EX, LOCK_NB, atomic_replace, flock
from numerics import CAP, COARSE_WEIGHT, NUMERICAL_ERRORS, PREFIX, build_fields, path, prepare
from provider import Ark
from skill_experiment import SCREEN_ARMS, compare, load_baseline, load_skill, match_rules

PHASES = ('single','blind','feedback')
KEYS = ('forces','normals','target_vf')


def workers_available():
    if hasattr(os,'sched_getaffinity'):
        workers = len(os.sched_getaffinity(0))
    else:
        workers = getattr(os,'process_cpu_count',os.cpu_count)() or 1
    if os.name == 'nt':
        # CPython's Windows process-pool wait group has a 61-worker limit.
        workers = min(61,workers)
    return workers


def unpack(data):
    source = ROOT/'data'
    meta = read(source/'manifest.json')
    manifest = source/'test_id300.jsonl'
    bundle = source/'physical.zip'
    if sha(manifest)!=meta['manifest_sha256'] or sha(bundle)!=meta['physical_zip_sha256']:
        raise ValueError('Bundled dataset hash mismatch')
    cases = rows(manifest)
    if len(cases)!=300 or len({row['group_id'] for row in cases})!=300:
        raise ValueError('Expected original 300 distinct ID groups')
    expected = {}
    for row in cases:
        case_id = row['source_task_id']
        if (not case_id.startswith('problem_') or not case_id[8:].isdecimal()
                or row['task_key']!='test_id/'+case_id or (row['nx'],row['ny'])!=(64,64)
                or set(row['assets'])!=set(KEYS)):
            raise ValueError('Unexpected task identity or asset scope')
        for name in KEYS:
            asset = row['assets'][name]
            member = asset['path']
            if PurePosixPath(member)!=PurePosixPath('raw/test_id',f'{case_id}_{name}.npy'):
                raise ValueError('Unexpected physical asset path')
            expected[member]=asset
    with ZipFile(bundle) as archive:
        if len(archive.namelist())!=900 or set(archive.namelist())!=set(expected):
            raise ValueError('Physical archive does not have 900 expected members')
        for member, asset in expected.items():
            target=data/member
            if target.is_file() and sha(target)==asset['sha256']:
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            temporary=target.with_suffix('.part')
            temporary.write_bytes(archive.read(member))
            if sha(temporary)!=asset['sha256']:
                raise ValueError('Physical member digest mismatch')
            atomic_replace(temporary,target)
    return cases,meta


class DryProposals:
    """Numerical smoke fixture with no network traffic or API credentials."""
    def propose(self,case,label,payload,count,previous=(), *, feedback_visible=True, initial_only=False):
        references = list(payload['reference_fields'])
        if label.startswith('revision'):
            assert previous and all(('prefix' in p)==(feedback_visible and not initial_only) for p in previous)
            if initial_only:
                assert all(p['initial_fe']['step']==0 and p['initial_fe']['C0']>0
                           and 'strain_energy_share0' in p['initial_fe'] for p in previous)
            elif feedback_visible:
                assert all(p['prefix']['C30']>0 for p in previous)
                assert all('strain_energy_share30' in p['prefix'] for p in previous)
        options=[]
        for index in range(count):
            variant=index+len(previous)+(1 if count==3 or label=='single' else 0)
            end=[.38+.11*(variant%4),.55]
            if payload['loads'][0]['xy']==end:
                end[1]=.35
            options.append(dict(base=references[1],strength='medium',
                                regions=[dict(source=references[0],box=[0.,.12,.5,.85],weight=.6)],
                                links=[dict(a=payload['loads'][0]['xy'],b=end,width=.08,delta=.15)],
                                patches=[],reason='numerical smoke'))
        dump(case/'requests'/label/'smoke_input.json',
             dict(count=count,previous_trials=previous,
                  matched_skill_rules=payload.get('matched_skill_rules', []),
                  skill_generation_guidance=payload.get('skill_generation_guidance')))
        return dict(status='fixture',recipes=options,seconds=0.,attempts=0,input_tokens=0,output_tokens=0)


def compare_arms(row, data, out, phases, cpu, api, api_slots, cap, skill=None, *,
                 variant=None, anchor=None, feedback_visible=True, initial_only=False):
    case = out/'cases'/row['source_task_id']
    run = case/'ab'/variant if variant else case
    active = [arm for arm in phases if not (run/arm/'result.json').is_file()]
    if not active:
        return
    try:
        reference = cpu.submit(prepare,row,data,case).result()
    except NUMERICAL_ERRORS as exc:
        for arm in active:
            dump(run/arm/'result.json',dict(case=row['task_key'],arm=arm,status='reference_failed',error=str(exc)))
        return
    payload = reference['payload']
    guidance = {}
    if skill is not None:
        features, matched = match_rules(payload, skill['rules'])
        guidance = skill.get('guidance', {})
        payload = {**payload, 'matched_skill_rules': [rule['advice'] for rule in matched]}
        dump(run/'SKILL_MATCH.json', dict(features=features, matched_rules=matched, guidance=guidance))
    reference_fe = reference['total_FE']
    coarse = reference['FE_by_kind'].get('coarse_initialization',0)
    ref_eq = reference_fe-(1-COARSE_WEIGHT)*coarse
    ref_seconds = sum(m['seconds'] for m in reference['methods'].values())

    def request(label,count,previous=()):
        inputs = {**payload, 'skill_generation_guidance': guidance[label]} if label in guidance else payload
        with api_slots:
            if initial_only:
                return api.propose(run,label,inputs,count,previous,initial_only=True)
            if feedback_visible:
                return api.propose(run,label,inputs,count,previous)
            return api.propose(run,label,inputs,count,previous,feedback_visible=False)

    def screen_candidates(candidates):
        jobs = {key:cpu.submit(path,row,data,case,key,PREFIX)
                for key in dict.fromkeys(c['design'] for c in candidates if 'design' in c)}
        seen = set()
        for candidate in candidates:
            key = candidate.get('design')
            if key is None:
                candidate['prefix'] = dict(status='invalid_recipe',error=candidate['error'])
            else:
                candidate['prefix'] = jobs[key].result()
                candidate['duplicate_layout'] = key in seen
                seen.add(key)

    def try_recipes(recipes, screen):
        designs = cpu.submit(build_fields,row,data,case,recipes).result()
        candidates = [dict(index=i+1,recipe=recipe,**design)
                      for i,(recipe,design) in enumerate(zip(recipes,designs))]
        if screen:
            screen_candidates(candidates)
        return candidates

    for arm in active:
        started = time.perf_counter()
        if arm=='single':
            # The trajectory Skill gives single and the feedback anchor separate roles.
            requests = [request('single' if 'single' in guidance else 'first',1)]
            candidates = try_recipes(requests[0]['recipes'],False)
        elif arm=='blind':
            requests = [request('blind',3)]
            candidates = try_recipes(requests[0]['recipes'],True)
        else:
            requests, candidates = [], []
            if anchor is not None:
                candidate, original_request = anchor
                candidates.append(dict(candidate))
                requests.append(dict(original_request, reused=True))
            initial_results = {}
            for index in range(len(candidates),3):
                previous = []
                for candidate in candidates:
                    item = dict(index=candidate['index'],recipe=candidate['recipe'])
                    if initial_only:
                        key = candidate.get('design')
                        if key is None:
                            probe = dict(status='invalid_recipe',error=candidate['error'])
                        else:
                            if key not in initial_results:
                                initial_results[key] = cpu.submit(initial_probe,row,data,case,key).result()
                            probe = initial_results[key]
                        item['initial_fe'] = {k:v for k,v in probe.get('feedback',probe).items()
                                              if k!='supplemental_FE'}
                    elif feedback_visible:
                        prefix = candidate['prefix']
                        item['prefix'] = prefix.get('feedback',{k:prefix.get(k) for k in ('status','error')})
                    previous.append(item)
                requests.append(request('first' if index==0 else f'revision_{index+1}',1,previous))
                new = try_recipes(requests[-1]['recipes'],not initial_only)[0]
                new['index'] = index+1
                new['duplicate_layout'] = ('design' in new and any(
                    new['design']==p.get('design') for p in candidates))
                candidates.append(new)
            if initial_only:
                screen_candidates(candidates)

        best = (next((c for c in candidates if 'design' in c),None) if arm=='single' else
                min((c for c in candidates if c['prefix']['status']=='valid'),
                    key=lambda c:(c['prefix']['C30'],c['index']),default=None))
        numerical = None if best is None else cpu.submit(path,row,data,case,best['design'],cap).result()
        unique = {c['design']:c for c in reversed(candidates) if 'design' in c}
        lost = [v['prefix'] for key,v in unique.items()
                if 'prefix' in v and (best is None or key!=best['design'])]
        losing_fe = sum(p.get('total_FE',0) for p in lost)
        model_cost = {k:sum(r[k] for r in requests)
                      for k in ('seconds','attempts','input_tokens','output_tokens')}
        final_fe = 0 if numerical is None else numerical['total_FE']
        cap_history = [] if numerical is None else numerical['history']
        rank = [c['index'] for c in sorted((c for c in candidates if c.get('prefix',{}).get('status')=='valid'),
                                          key=lambda c:(c['prefix']['C30'],c['index']))]
        budget_history = [r for r in cap_history if r['fe']+ref_eq+losing_fe<=501]
        good = numerical is not None and numerical['status']!='failed'
        result = dict(case=row['task_key'],arm=arm,cap=cap,
                      status=numerical['status'] if numerical else 'no_usable_candidate',
                      requests=[{k:v for k,v in x.items() if k!='recipes'} for x in requests],
                      model_cost=model_cost,candidates=candidates,rank=rank,
                      winner=best['index'] if best else None,
                      selected_path=best['design'] if best else None,
                      distinct_layouts=len(unique),
                      valid_prefixes=len(rank), reference_fe=reference_fe,
                      reference_eqfe=ref_eq, losing_FE=losing_fe, winner_FE=final_fe,
                      total_FE=reference_fe+losing_fe+final_fe,total_eqfe=ref_eq+losing_fe+final_fe,
                      C_cap=numerical.get('C500') if numerical else None,
                      C_at_501=budget_history[-1]['compliance'] if good and budget_history else None,
                      budget_converged=bool(good and numerical['status']=='converged' and
                                            ref_eq+losing_fe+final_fe<=501),
                      stop_step=numerical['stop_step'] if numerical else None,
                      error=numerical['error'] if numerical else None,
                      processing_work_seconds=ref_seconds+model_cost['seconds']+
                          (numerical['seconds'] if numerical else 0.)+sum(p.get('seconds',0.) for p in lost),
                      phase_wall_seconds_this_run=time.perf_counter()-started)
        if initial_only:
            result['archive_initial_FE'] = sum(p['supplemental_FE'] for p in initial_results.values())
        dump(run/arm/'result.json',result)


def summary(out, selected, historical=None):
    records = {(r['source_task_id'],phase):read(out/'cases'/r['source_task_id']/phase/'result.json')
               for r in selected for phase in PHASES
               if (out/'cases'/r['source_task_id']/phase/'result.json').is_file()}
    arms, comparisons = {}, {}
    for phase in PHASES:
        xs = [v for (k,a),v in records.items() if a==phase]
        arms[phase] = dict(completed=len(xs), expected=len(selected),
                           converged=sum(x['status']=='converged' for x in xs),
                           budget_converged=sum(x.get('budget_converged',False) for x in xs),
                           failed=sum(x['status'] not in ('converged','censored') for x in xs))
        for key in ('total_eqfe','phase_wall_seconds_this_run','processing_work_seconds','distinct_layouts'):
            values = [x[key] for x in xs if key in x]
            arms[phase]['mean_'+key] = mean(values) if values else None
        if phase!='single':
            for base in (('single',) if phase=='blind' else ('single','blind')):
                pairs=[(x,records[(k,base)]) for (k,a),x in records.items()
                       if a==phase and (k,base) in records]
                result = dict(cases=len(pairs))
                for key in ('C_cap','C_at_501'):
                    gains=[100*(1-a[key]/b[key]) for a,b in pairs if a.get(key) is not None and b.get(key)]
                    result[key]=dict(pairs=len(gains),mean_gain_pct=mean(gains) if gains else None,
                                     better_gt_1=sum(g>1 for g in gains),worse_gt_1=sum(g<-1 for g in gains))
                comparisons[phase+' vs '+base]=result
    fields=('case','arm','status','cap','winner','stop_step','C_cap','C_at_501','budget_converged',
            'valid_prefixes','distinct_layouts','reference_FE','losing_FE','winner_FE','total_FE',
            'total_eqfe','phase_wall_seconds_this_run','processing_work_seconds','error')
    file = out/'results.csv'
    with file.with_suffix('.tmp').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records.values())
    atomic_replace(file.with_suffix('.tmp'),file)
    dump(out/'SUMMARY.json',dict(arms=arms,paired=comparisons))
    if historical is not None:
        source, baseline = historical
        compare(out, records.values(), baseline, source)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command',choices=('verify','smoke','run'))
    cli.add_argument('--output',type=Path)
    cli.add_argument('--env-file',type=Path,default=ROOT/'.env.zj')
    cli.add_argument('--frozen-skill',action='store_true',
                     help='Run with the original or explicitly selected frozen Skill')
    cli.add_argument('--skill-file',type=Path,
                     help='Optional alternative Skill JSON for --frozen-skill')
    cli.add_argument('--historical-baseline',type=Path,
                     help='Optional locally supplied historical baseline for all enabled Skill arms')
    cli.add_argument('--arm',choices=(*PHASES,'all'),default='all')
    cli.add_argument('--workers',type=int,default=workers_available())
    cli.add_argument('--api-workers',type=int,default=4)
    cli.add_argument('--api-interval',type=float,default=8.)
    cli.add_argument('--limit',type=int)
    args=cli.parse_args()
    if (args.workers<1 or args.api_workers<1 or args.api_interval<0 or args.limit is not None
            and not 1<=args.limit<=300 or os.name=='nt' and args.workers>61):
        cli.error('Invalid worker, interval or case limit')
    if (args.skill_file is not None or args.historical_baseline is not None) and not args.frozen_skill:
        cli.error('--skill-file and --historical-baseline require --frozen-skill')
    output_name = 'smoke_results' if args.command=='smoke' else 'results'
    if args.frozen_skill:
        output_name += '_skill'
        if args.skill_file is not None:
            output_name += '_'+args.skill_file.stem
    out = (args.output or ROOT/output_name).resolve()
    out.mkdir(parents=True,exist_ok=True)
    data = out/'dataset'
    with (out/'RUN.lock').open('a+') as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        full, provenance = unpack(data)
        print(f'Dataset verified: {len(full)} cases (900 physical files)',flush=True)
        protocol = dict(data=provenance,model=MODEL,reasoning='low',cap=CAP,prefix=PREFIX,
                        selector='minimum_valid_C30_then_index')
        skill, historical = None, None
        available = PHASES
        if args.frozen_skill:
            skill_file = args.skill_file or ROOT/'data'/'frozen_multiref_skill.json'
            baseline_file = args.historical_baseline or ROOT/'data'/'historical_no_skill.json'
            skill = load_skill(skill_file)
            if 'single' not in skill.get('guidance', {}):
                available = SCREEN_ARMS
            if args.arm != 'all' and args.arm not in available:
                cli.error('This Skill has no single-generation guidance')
            baseline_arms = available if args.historical_baseline is not None else SCREEN_ARMS
            historical = load_baseline(baseline_file, protocol, full, baseline_arms)
            print(f'Skill {skill_file.name} and {len(historical[1])} historical comparison records verified',
                  flush=True)
        if args.command=='verify':
            return
        smoke = args.command=='smoke'
        cap = 35 if smoke else CAP
        selected = full[:args.limit or (1 if smoke else len(full))]
        identity=dict(protocol,model='fixture' if smoke else MODEL,cap=cap,
                      code={name:sha(ROOT/name) for name in
                            ('run_id300.py','numerics.py','provider.py','fusion.py')})
        if args.frozen_skill:
            identity['frozen_skill_sha256'] = sha(skill_file)
            identity['historical_no_skill_sha256'] = sha(baseline_file)
            identity['code']['skill_experiment.py'] = sha(ROOT/'skill_experiment.py')
        config=out/'CONFIG.json'
        if config.is_file() and read(config)!=identity:
            cli.error('Output identity changed. Use a new output directory.')
        dump(config,identity)
        phases=available if args.arm=='all' else (args.arm,)
        api=DryProposals() if smoke else Ark(args.env_file,args.api_interval)
        print(f'Starting {len(selected)} cases, arms={phases}, FE workers={args.workers}, API workers={args.api_workers}',flush=True)
        try:
            with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
                job=partial(compare_arms,data=data,out=out,phases=phases,cpu=pool,api=api,
                            api_slots=Semaphore(args.api_workers),cap=cap,skill=skill)
                with ThreadPoolExecutor(max_workers=max(2*args.workers,2*args.api_workers)) as coordinator:
                    work={coordinator.submit(job,row):row['task_key'] for row in selected}
                    for index,task in enumerate(as_completed(work),1):
                        task.result()
                        print(f'{index}/{len(selected)} {work[task]} recorded',flush=True)
                        if index%5==0:
                            summary(out,selected,None if smoke else historical)
            summary(out,selected,None if smoke else historical)
        finally:
            if not smoke:
                api.close()


if __name__=='__main__':
    multiprocessing.freeze_support()
    main()
