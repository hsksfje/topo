#!/usr/bin/env python3
"""Portable experiment: Fixed20 × P1–P5, ID300, then winner-only ablations."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from csv import DictWriter
import gzip
import json
from multiprocessing import get_context
from pathlib import Path

from run import Workflow, ROOT, DATA, bind, worker_default
from capped import gate, score
from dataset import bundled, install_reference_cache, materialize
from experiment import evaluate_case, measured, shortlist_losing_fe, shortlist_winner
from initskill.methods.report07_complete_v1.common import MODEL, digest, dump, read, sha
from locking import LOCK_EX, LOCK_NB, flock
from numerics import CAP, PROTOCOL, path
from pack_fixed20 import PAIRS
from protocols import POLICIES, template_for
from provider import Ark
from run import SLOTS
from skill_updates import historical, live_evidence, write_version

EVIDENCE = ROOT/'experiment_outputs'/'train1000'


def save_table(folder, table, details=None):
    folder.mkdir(parents=True, exist_ok=True)
    dump(folder/'SUMMARY.json', dict(arms=table, **(details or {})))
    columns = ['arm', *next(iter(table.values()))]
    tmp = folder/'results.csv.part'
    with tmp.open('w',encoding='utf-8-sig',newline='') as file:
        writer=DictWriter(file,fieldnames=columns)
        writer.writeheader()
        writer.writerows({'arm': name,**values} for name,values in table.items())
    tmp.replace(folder/'results.csv')


def package_identity():
    inputs = read(EVIDENCE/'PACKAGE_SHA256.json')
    for relative, expected in inputs.items():
        if sha(EVIDENCE/relative) != expected:
            raise ValueError(f'Training evidence checksum mismatch: {relative}')
    return sha(EVIDENCE/'PACKAGE_SHA256.json')


def prepare_shared(root, splits, dry):
    subsets = {name: (rows[:2] if dry else rows) for name,rows in splits.items()}
    physical = root/'physical'
    materialize(sum(subsets.values(),[]), DATA/'physical.zip', physical)
    index = root/'train1000_index.json'
    if not index.exists():
        rows = historical(EVIDENCE/'multiref_history.zip',subsets['train1000'],physical)
        with gzip.open(EVIDENCE/'fixed20.json.gz','rt') as file:
            fixed = json.load(file)
        with gzip.open(EVIDENCE/'representative_density0.json.gz','rt') as file:
            snapshots = json.load(file)
        for item, source in zip(rows,subsets['train1000']):
            key = source['source_task_id']
            indexed = fixed[key]
            item['fixed20_contrasts'] = [dict(method=a, control=b) for a,b in PAIRS]
            # Reuse duplicate methods only if stop and terminal cohesion agree.
            for method,outcome in indexed.items():
                previous = item['trajectories'].get(method)
                if (previous and previous['status']==outcome['status']
                        and previous['stop_step']==outcome['stop_step']
                        and abs(previous['Ccap']-outcome['Ccap'])<1e-3):
                    previous['fixed20_checkpoints'] = {k:outcome[k] for k in ('C0','C10','C20','C30')}
                else:
                    name = f'fixed20/{method}' if previous else method
                    item['trajectories'][name] = dict(outcome, T500=(
                        outcome['stop_step'] if outcome['status']=='converged' else 500))
            item['fixed20_snapshot_summary'] = snapshots.get(key,{})
        dump(index,rows)
    return physical,read(index)


class MatrixWorkflow(Workflow):
    def __init__(self,args,config,splits,out,api,pool,shared,history,policy,extended):
        if config['fixture']:
            config = dict(config,cap=32)
        super().__init__(args,config,splits,out,api,pool)
        self.shared = shared
        self.bundled_data = shared/'physical'
        self.source_history = history
        self.policy = policy
        self.extended = extended
        self.fixed20 = config['fixed20']
        self.closed_loop = config['closed_loop']
        self.prompts['template'] = template_for(self.prompts['template'],policy)
        mode = f'Protocol: {policy.guidance} '
        mode += ('COARSE80 is an optional current-case reference.' if extended
                 else 'Only this case’s original online references are deployable.')
        mode += (' Fixed20 historical layouts are evidence only.'
                 if self.fixed20 else 'The Fixed20 archive is excluded from evidence.')
        for key in ('evidence','condense','update','repair_lessons','repair_patch'):
            self.prompts[key] += '\n'+mode

    def prepare(self):
        bind(self.out/'train'/'PANEL.json',dict(seed=self.config['seed'],quotas=self.quotas,
                                              cases=[r['group_id'] for r in self.panel]))
        index = self.out/'train'/'HISTORY.json'
        if not index.exists():
            rows = self.source_history if self.fixed20 else historical(
                EVIDENCE/'multiref_history.zip', self.train, self.bundled_data)
            bind(index, rows)
        self.history = {r['case_id']:r for r in read(index)}
        if not self.smoke and not self.extended:
            stamp = self.shared/'cached_references.json'
            if not stamp.exists():
                restored = install_reference_cache({'train':self.panel,'valid':self.valid},
                    DATA/'reference_cache.zip', self.shared/'three', PROTOCOL)
                dump(stamp,dict(cases=restored))

    def rollout(self,stage,rows,arms,version=None,*,data=None,policy=None,extended=None,
                ranking=None):
        from concurrent.futures import ThreadPoolExecutor, as_completed
        policy = self.policy if policy is None else policy
        extended = self.extended if extended is None else extended
        ranking = (policy.probe or 0) if ranking is None else ranking
        instruction = version['text'] if version else None
        shared_arms = set(arms) <= {'uniform','coarse30','equal_mean'}
        baseline_arms = (stage in ('train','valid') and version is None and arms == ('llm_fe',))
        if stage in ('train','valid') and arms == ('s0',) and version:
            baseline_arms = True
        if baseline_arms:
            token = digest(dict(policy=self.config['policy'], menu=self.config['menu'],
                                role=arms[0], skill=instruction, model=self.config['model']))
            run_root = self.shared/'generated_baselines'/token
        else:
            run_root = self.shared/'common' if shared_arms else self.out
        root = run_root/stage
        menu = self.shared/('four' if extended else 'three')/stage/'cases'
        results={}
        def work(row):
            return evaluate_case(row,data or self.bundled_data,root,self.api,self.prompts,
                self.config['cap'],arms,instruction,
                variants={a:instruction for a in arms if version and a==version['name']},
                numerical=self.numerical, model_id=self.config['model'], selection_step=ranking,
                policy=policy,extended=extended and not shared_arms,
                reference_case=(self.shared/'three'/stage/'cases'/row['source_task_id']
                                if shared_arms else menu/row['source_task_id']))
        with ThreadPoolExecutor(max_workers=min(self.args.case_workers,len(rows))) as threads:
            jobs={threads.submit(work,row):row['task_key'] for row in rows}
            for i,job in enumerate(as_completed(jobs),1):
                results[jobs[job]]=job.result()
                if i%25==0 or i==len(rows):
                    print(f'{self.out.name}/{stage} {",".join(arms)}: {i}/{len(rows)}',flush=True)
        return [result for row in rows for result in results[row['task_key']]]

    def gate(self, phase, candidate, parent, reference):
        result=self.rollout('valid',self.valid,(candidate['name'],),candidate)
        decision=gate(result,self.uniform,reference,self.config['cap'])
        if self.smoke:
            decision['passed']=True
            decision['fixture_override']=True
        folder=self.out/'versions'/candidate['name']
        bind(folder/'GATE.json',decision)
        save_table(folder,{arm[0]['arm']:score(arm,self.uniform,self.config['cap'])
                           for arm in (result,reference,self.uniform)},dict(gate=decision))
        print(f"{self.out.name}/{phase} {candidate['name']}: {decision['passed']}",flush=True)
        return decision,result

    def train_baselines(self):
        self.prepare()
        s0=self.version('s0',{slot:[] for slot in SLOTS})
        baseline=self.rollout('train',self.panel,('llm_fe',))
        fixed=self.rollout('train',self.panel,('s0',),s0)
        u=self.rollout('train',self.panel,('uniform',))
        save_table(self.out/'train'/'baselines',{
            x[0]['arm']:score(x,u,self.config['cap']) for x in (u,baseline,fixed)})
        return s0,{r['case']:r for r in baseline},{r['case']:r for r in fixed}

    def initial(self):
        if self.closed_loop:
            return super().initial()
        self.prepare()
        s0=self.version('s0',{slot:[] for slot in SLOTS})
        self.uniform=self.rollout('valid',self.valid,('uniform',))
        reference=self.rollout('valid',self.valid,('s0',),s0)
        rejected=[]
        candidate,valid=self.try_round('P0',s0,reference,[],rejected,history=list(self.history.values()))
        bind(self.out/'INITIAL.json',dict(selected=candidate['name'] if candidate else None,
                                         rejected=rejected,fixture=self.smoke))
        return candidate,valid,rejected,{},{}

    def audit_train_candidates(self, bare, s0):
        if self.policy.probe != 30 or not self.policy.sequential or self.smoke:
            return {}
        from evolution import audit_alternatives
        file = self.out/'train'/'baselines'/'LOSER_AUDIT.json'
        if file.exists():
            return read(file)
        token = digest(dict(policy=self.config['policy'],menu=self.config['menu'],role='s0',
                            skill=self.version('s0',{k:[] for k in SLOTS})['text'],model=self.config['model']))
        stage = self.shared/'generated_baselines'/token/'train'/'cases'
        important = []
        def c30(record):
            return next((c['prefix'].get('C30') for c in record.get('candidates',[])
                         if c['index'] == record.get('winner')), None)
        from capped import steps
        for row in self.panel:
            k = row['task_key']
            a, b = c30(s0[k]),c30(bare[k])
            difference = steps(s0[k])-steps(bare[k])
            if a is not None and b is not None and a < b and difference > 0:
                important.append((difference,k,row))
        jobs={key:self.cpu_pool.submit(audit_alternatives,row,self.bundled_data,
              stage/row['source_task_id'],s0[key],self.config['cap'])
              for _,key,row in sorted(important,reverse=True)[:6]}
        result={key:job.result() for key,job in jobs.items()}
        bind(file,result)
        return result

    def train_version(self,version,bare):
        results=self.rollout('train',self.panel,(version['name'],),version)
        u=self.rollout('train',self.panel,('uniform',))
        save_table(self.out/'versions'/version['name']/'train',{
            version['name']:score(results,u,self.config['cap']),
            'llm_fe':score(list(bare.values()),u,self.config['cap'])})
        return {r['case']:r for r in results}

    def finish(self, test_rows):
        frozen=self.out/'skill'/'FROZEN.json'
        if not frozen.exists() and not self.evolve():
            s0=self.version('s0',{slot:[] for slot in SLOTS})
            from distill import text_file
            text_file(frozen.parent/'Skill.md',s0['text'])
            bind(frozen,dict(version='s0',skill_sha256=s0['sha256'],fixture=self.smoke,
                             fallback='P0 did not pass Valid100'))
        info=read(frozen)
        text=frozen.parent/'Skill.md'
        if sha(text)!=info['skill_sha256'] or info['fixture']!=self.smoke:
            raise ValueError('Frozen Skill identity changed')
        if info['version']!='s0':
            g=self.out/'versions'/info['version']/'GATE.json'
            if sha(g)!=info['gate_sha256'] or not read(g)['passed']:
                raise ValueError('Frozen version lacks an accepted gate')
        version=dict(name='llm_skill_fe', text=text.read_text(encoding='utf-8'))
        r=self.rollout('id300',test_rows,('llm_skill_fe',),version)
        u=self.rollout('id300',test_rows,('uniform',))
        metrics=score(r,u,self.config['cap'])
        save_table(self.out/'id300',{'llm_skill_fe':metrics,'uniform':score(u,u,self.config['cap'])},
                   dict(frozen=info,protocol=self.config['policy'],menu=self.config['menu']))
        return metrics, version, info

    def evolve(self):
        if self.closed_loop:
            return super().evolve()
        candidate,*_=self.initial()
        if candidate is None:
            return False
        from distill import text_file
        target=self.out/'skill'/'Skill.md'
        text_file(target,candidate['text'])
        bind(target.parent/'FROZEN.json',dict(version=candidate['name'],skill_sha256=candidate['sha256'],
             gate_sha256=sha(self.out/'versions'/candidate['name']/'GATE.json'),fixture=self.smoke))
        return True


def work_plan(args, root, shared, splits, api, pool, history, menu, protocol, *,
              fixed20=True, closed_loop=True, rounds=None, suffix=None):
    out=root/menu/protocol if not suffix else root/'ablation'/suffix
    out.mkdir(parents=True,exist_ok=True)
    config=bind(out/'RUN.json',dict(
        fixture=args.command=='smoke', cap=32 if args.command=='smoke' else CAP,
        seed=20261209, language='en', model=args.model, teacher_model=args.teacher_model or args.model,
        rounds=args.rounds if rounds is None else rounds, selection_step=POLICIES[protocol].probe or 0,
        closed_loop=closed_loop, fixed20=fixed20, policy=protocol, menu=menu,
        bundle=sha(DATA/'SHA256.json'), training_package=args.training_package,
        code=args.code_identity,
        protocol=PROTOCOL.json(),
    ))
    return MatrixWorkflow(args,config,splits,out,api,pool,shared,history,POLICIES[protocol],menu=='F2')


def run_screen(args, root, shared, splits, api, pool, history, test):
    probe = work_plan(args,root,shared,splits,api,pool,history,'F1','P1')
    references = probe.rollout('id300',test,('uniform','coarse30','equal_mean'))
    u = [row for row in references if row['arm']=='uniform']
    table = {arm:score([row for row in references if row['arm']==arm],u,probe.config['cap'])
             for arm in ('uniform','coarse30','equal_mean')}
    save_table(root/'fixed_id300',table)
    scoreboard={}
    for protocol in POLICIES:
        for menu in ('F1','F2'):
            print(f'=== {protocol} / {menu} ===',flush=True)
            flow=work_plan(args,root,shared,splits,api,pool,history,menu,protocol)
            metrics,_,info=flow.finish(test)
            scoreboard[f'{menu}-{protocol}']=dict(metrics, frozen_version=info['version'],
                    fallback=info.get('fallback'),menu=menu,protocol=protocol)
            save_table(root/'screen',scoreboard)
    ranked=sorted(scoreboard,key=lambda key:(scoreboard[key]['mean_T'],key))
    winner=ranked[0]
    result=dict(winner=winner,ranking=ranked,selection='lowest full-denominator capped mean iterations; stable identifier breaks ties')
    bind(root/'selection.json',result)
    print(f"ID300 winner: {winner} ({scoreboard[winner]['mean_T']:.2f} capped OC steps)",flush=True)
    return result


def load_winner(root):
    selection=read(root/'selection.json')
    menu,protocol=selection['winner'].split('-')
    directory=root/menu/protocol
    meta=read(directory/'skill'/'FROZEN.json')
    frozen=directory/'skill'/'Skill.md'
    if sha(frozen)!=meta['skill_sha256']:
        raise ValueError('Winner Skill digest changed')
    return menu,protocol,meta,dict(name='llm_skill_fe',text=frozen.read_text(encoding='utf-8'))


def ablate_first(flow, test, meta, skill):
    u=flow.rollout('id300',test,('uniform',))
    # The requested fixed three-reference, three-request, 30-step factorial.
    arms=('llm','llm_skill','llm_fe','llm_skill_fe')
    rows=flow.rollout('ablate_factorial',test,arms,skill,policy=POLICIES['P1'],extended=False)
    table={arm:score([r for r in rows if r['arm']==arm],u,flow.config['cap']) for arm in arms}
    save_table(flow.out/'ablation_factorial',table,dict(
        protocol='P1',menu='F1',winner_native_protocol=flow.config['policy'],
        winner_native_menu=flow.config['menu'],
        interpretation='Fixed-protocol Skill × FE diagnostic. If the winner is not F1-P1, this tests transfer of its Skill.'))
    s0=flow.out/'versions'/'s0'/'Skill.md'
    p0=flow.out/'versions'/'p0_1'/'Skill.md'
    initial=read(flow.out/'INITIAL.json')
    if initial['selected']:
        p0=flow.out/'versions'/initial['selected']/'Skill.md'
    else:
        p0=None
    definitions={'s0':s0, 'final':flow.out/'skill'/'Skill.md'}
    if p0 is not None:
        definitions['p0']=p0
    native={}
    cached={}
    for stage, source in definitions.items():
        file_hash=sha(source)
        if file_hash in cached:
            native[stage]=cached[file_hash]
            continue
        if stage=='final':
            result=flow.rollout('id300',test,('llm_skill_fe',),skill)
        elif file_hash==meta['skill_sha256']:
            result=flow.rollout('id300',test,('llm_skill_fe',),skill)
        else:
            variant=dict(name=stage,text=source.read_text(encoding='utf-8'))
            result=flow.rollout('ablate_native',test,(stage,),variant)
        native[stage]=cached[file_hash]=score(result,u,flow.config['cap'])
    save_table(flow.out/'ablation_native',native,dict(protocol=flow.config['policy'],menu=flow.config['menu'],
          comparisons={'distillation':['s0','p0'] if p0 else None,
                       'multiround':['p0','final'] if p0 else None},
          warning='No P0 passed Valid100' if not p0 else None))
    return u


def one_pool_diagnostics(flow, test, uniform, skill):
    # Keep the actual winner's first proposal and use the main sequential FE
    # protocol for the paired two-revision counterfactual.
    from concurrent.futures import ThreadPoolExecutor
    same_pool = flow.config['policy']=='P1'
    native=flow.out/'id300'
    stage='id300' if same_pool else 'ablate_anchored'
    root=flow.out/stage
    def evaluate(row):
        case=root/'cases'/row['source_task_id']
        native_case=native/'cases'/row['source_task_id']
        arm='llm_skill_fe'
        official=native_case/arm/'result.json'
        if not same_pool:
            evaluate_case(row,flow.bundled_data,root,flow.api,flow.prompts,flow.config['cap'],(arm,),skill['text'],
                numerical=flow.numerical,model_id=flow.config['model'],selection_step=30,
                policy=POLICIES['P1'],extended=flow.extended,
                reference_case=flow.shared/('four' if flow.extended else 'three')/'id300'/'cases'/row['source_task_id'],
                seed_result=official)
        c30=read(case/arm/'result.json')
        choices=c30.get('candidates',[])
        setup=c30['reference_eqfe']
        cap=flow.config['cap']

        def completed(entry, losing=0):
            from experiment import missing
            if not entry or 'design' not in entry:
                return dict(missing(setup,'No candidate for diagnostic',losing),case=row['task_key'])
            final=flow.numerical(path,row,flow.bundled_data,case,entry['design'],cap)
            return dict(measured(final,setup,losing),case=row['task_key'])

        first=completed(choices[0] if choices else None)
        c18,_=shortlist_winner(choices,18,
                   lambda key:read(case/'paths'/key/'checkpoint.json')['history'])
        losing,_=shortlist_losing_fe(choices,c18)
        return first,c30,completed(c18,losing)

    with ThreadPoolExecutor(max_workers=min(flow.args.case_workers,len(test))) as threads:
        triplets=list(threads.map(evaluate,test))
    save_table(flow.out/'ablation_shortlist', {key:score(list(values),uniform,flow.config['cap'])
               for key,values in zip(('first_direct','same_pool_C30','same_pool_C18'),zip(*triplets))},
               dict(native_pool=same_pool, stage=stage,
                    interpretation='The C30/C18 comparison keeps actual 30-step trials. '
                                   'For non-P1 winners the sequential pool preserves their first recipe.'))


def second_batch(args,root,shared,splits,api,pool,history,test,flow,skill,uniform):
    menu,protocol=flow.config['menu'],flow.config['policy']
    # Compare P0 variants under the winning online protocol, regardless of
    # how many updates the final winner received.
    p0_name=read(flow.out/'INITIAL.json')['selected']
    results={}
    if p0_name:
        p0=flow.out/'versions'/p0_name/'Skill.md'
        variant=dict(name='p0',text=p0.read_text(encoding='utf-8'))
        rr=flow.rollout('ablate_evidence',test,('p0',),variant)
        results['p0_full_evidence']=score(rr,uniform,flow.config['cap'])
    else:
        dump(root/'ablation'/'P0_REFERENCE.json',dict(status='no_accepted_p0'))
    for label,use_fixed,closed in (('without_fixed20',False,True),('without_closed_loop',True,False)):
        alt=work_plan(args,root,shared,splits,api,pool,history,menu,protocol,
                      fixed20=use_fixed,closed_loop=closed,rounds=0,suffix=label)
        # Reuse identical baseline responses and physical outputs by running
        # the paired P0-only branch under its own checksummed namespace.
        metrics,_,_ = alt.finish(test)
        results[label]=metrics
    save_table(root/'ablation'/'evidence',results,dict(protocol=protocol,menu=menu,
        reference_P0_accepted=bool(p0_name), baseline='P0 with both evidence sources'))
    one_pool_diagnostics(flow,test,uniform,skill)


class FixtureAPI:
    def close(self):
        pass

    def request_candidates(self,case,label,inputs,count,guidance,validate_item,**kwargs):
        from smoke_fixture import DryAPI
        if label.startswith(('lessons_','condense_','version_patch')):
            return DryAPI().request_candidates(case,label,inputs,count,guidance,validate_item,**kwargs)
        refs=list(inputs['reference_fields'])
        slot=inputs['candidate_slot']
        if inputs['feedback_visible'] and slot>1:
            assert all('prefix' in prior for prior in inputs['previous_trials'])
        elif not inputs['feedback_visible']:
            assert all('prefix' not in prior for prior in inputs['previous_trials'])
        recipes=[]
        for n in range(count):
            k=slot+n
            recipes.append(validate_item(dict(base=refs[(k-1)%len(refs)],strength='weak',
                regions=[dict(source=refs[k%len(refs)],box=[.05,.1,.70,.9],weight=.12+.03*k)],
                links=[],patches=[],reason='Offline smoke fixture')))
        directory=case/'requests'/label
        bind(directory/'request.json',dict(system=guidance,user=inputs))
        result=dict(status='ok',recipes=recipes,attempts=0,errors=[],seconds=0.)
        bind(directory/'decision.json',result)
        return result


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('verify','prepare','smoke','screen','ablate-first','ablate-second','all'))
    parser.add_argument('--out',type=Path)
    parser.add_argument('--env-file',type=Path)
    parser.add_argument('--model',default=MODEL)
    parser.add_argument('--teacher-model')
    parser.add_argument('--cpu-workers',type=int,default=worker_default())
    parser.add_argument('--case-workers',type=int)
    parser.add_argument('--teacher-workers',type=int,default=8)
    parser.add_argument('--api-interval',type=float,default=1.)
    parser.add_argument('--rounds',type=int,choices=range(5),default=4)
    parser.add_argument('--retry-teacher',action='store_true')
    args=parser.parse_args()
    if args.case_workers is None:
        args.case_workers=max(8,args.cpu_workers*2)
    if min(args.cpu_workers,args.case_workers,args.teacher_workers)<1 or args.api_interval<0:
        parser.error('Positive worker counts and a nonnegative API interval are required')
    dry=args.command=='smoke'
    if dry:
        args.rounds=0
    root=(args.out or ROOT/'runs'/('smoke' if dry else 'formal')).resolve()
    root.mkdir(parents=True,exist_ok=True)
    shared=root/'shared'
    args.code_identity=digest({str(p.relative_to(ROOT)):sha(p) for p in
        [*ROOT.glob('*.py'),*(ROOT/'src').rglob('*.py'),*(ROOT/'prompts'/'en').glob('*')]})
    args.training_package=package_identity()
    splits=bundled(DATA)
    with (root/'RUN.lock').open('a+') as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        bind(root/'EXPERIMENT.json',dict(
            fixture=dry, model=args.model,teacher_model=args.teacher_model or args.model,
            rounds=args.rounds, package=args.training_package, code=args.code_identity, test='ID300 only'))
        physical,history=prepare_shared(shared,splits,dry)
        if args.command in ('verify','prepare'):
            print(f'Checked and staged {len(history)} Train1000 histories, Fixed20 and all physical inputs.')
            return
        api=FixtureAPI() if dry else Ark(args.env_file or (ROOT/'.env' if (ROOT/'.env').is_file() else None),
                                         args.api_interval,retry_failed=args.retry_teacher)
        test=splits['test_id300'][:2] if dry else splits['test_id300']
        try:
            with ProcessPoolExecutor(max_workers=args.cpu_workers,mp_context=get_context('spawn')) as pool:
                if args.command in ('screen','all','smoke'):
                    run_screen(args,root,shared,splits,api,pool,history,test)
                if args.command in ('ablate-first','ablate-second','all','smoke'):
                    menu,protocol,meta,skill=load_winner(root)
                    flow=work_plan(args,root,shared,splits,api,pool,history,menu,protocol)
                    if args.command in ('ablate-first','all','smoke'):
                        ablate_first(flow,test,meta,skill)
                    if args.command in ('ablate-second','all','smoke'):
                        if not (flow.out/'ablation_native'/'SUMMARY.json').is_file():
                            raise ValueError('Run ablate-first on the selected winner before ablate-second')
                        uniform=flow.rollout('id300',test,('uniform',))
                        second_batch(args,root,shared,splits,api,pool,history,test,flow,skill,uniform)
        finally:
            api.close()


if __name__=='__main__':
    try:
        main()
    except (ValueError,RuntimeError,OSError) as error:
        raise SystemExit(f'ERROR: {error}') from error
