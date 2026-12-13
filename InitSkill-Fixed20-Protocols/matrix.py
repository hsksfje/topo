#!/usr/bin/env python3
"""Portable experiment: Fixed20 × P1–P5, ID300, then development and winner-native ablations."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from multiprocessing import get_context
from pathlib import Path

from run import Workflow, ROOT, DATA, SLOTS, bind, worker_default
from ablations import development, id300, save_table
from capped import gate, score
from dataset import bundled, install_reference_cache, materialize
from id300_cache import restore as restore_id300_cache
from experiment import evaluate_case
from initskill.methods.report07_complete_v1.common import MODEL, digest, dump, read, sha
from locking import LOCK_EX, LOCK_NB, flock
from numerics import CAP, PROTOCOL
from pack_fixed20 import PAIRS
from protocols import POLICIES, template_for
from provider import Ark
from skill_updates import historical

EVIDENCE = ROOT/'experiment_outputs'/'train1000'
# Adding the numerical cache leaves the rollout, gates and ablations intact.
PREVIOUS_ABLATION_CODE = '4489f87e1f505bb60cd200f9e6ed192ea2e87279631d4363379e76107911c9bd'
COMPATIBLE_SCREEN_CODES = {
    '22808f8d7f5fd046773a786c269d1821e9d2b1ce265b013f11ab591bcfb58b84',
    PREVIOUS_ABLATION_CODE,
}


def resume_code(file, current, compatible):
    previous = read(file).get('code') if file.is_file() else None
    return previous if previous in compatible else current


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

    def baseline_root(self, arm, skill=None):
        token = digest(dict(policy=self.config['policy'], menu=self.config['menu'],
                            role=arm, skill=skill, model=self.config['model']))
        return self.shared/'generated_baselines'/token

    def rollout(self,stage,rows,arms,version=None,*,data=None,policy=None,extended=None,
                ranking=None, reference_stage=None, seed_stage=None, seed_arm=None, skill_slots=None):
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
            run_root = self.baseline_root(arms[0], instruction)
        else:
            run_root = self.shared/'common' if shared_arms else self.out
        root = run_root/stage
        menu = self.shared/('four' if extended else 'three')/(reference_stage or stage)/'cases'
        results={}
        def work(row):
            return evaluate_case(row,data or self.bundled_data,root,self.api,self.prompts,
                self.config['cap'],arms,instruction,
                variants={a:instruction for a in arms if version and a==version['name']},
                numerical=self.numerical, model_id=self.config['model'], selection_step=ranking,
                policy=policy,extended=extended and not shared_arms,
                reference_case=(self.shared/'three'/stage/'cases'/row['source_task_id']
                                if shared_arms else menu/row['source_task_id']),
                skill_slots=skill_slots, seed_result=(
                    seed_stage/'cases'/row['source_task_id']/seed_arm/'result.json'
                    if seed_stage is not None else None))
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

    def freeze(self):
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
        return dict(name='llm_skill_fe', text=text.read_text(encoding='utf-8')), info

    def finish(self, test_rows):
        version, info = self.freeze()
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
    out=root/menu/protocol if not suffix else root/'ablation'/'development'/suffix
    out.mkdir(parents=True,exist_ok=True)
    config=bind(out/'RUN.json',dict(
        fixture=args.command=='smoke', cap=32 if args.command=='smoke' else CAP,
        seed=20261209, language='en', model=args.model, teacher_model=args.teacher_model or args.model,
        rounds=args.rounds if rounds is None else rounds, selection_step=POLICIES[protocol].probe or 0,
        closed_loop=closed_loop, fixed20=fixed20, policy=protocol, menu=menu,
        bundle=sha(DATA/'SHA256.json'), training_package=args.training_package,
        code=args.screen_code if suffix is None else args.development_code,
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
    parser.add_argument('command',choices=('verify','prepare','smoke','screen','ablate-train','ablate-id300',
                                         'ablate-id300-first','ablate-id300-second','all'))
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
        args.rounds=1
    root=(args.out or ROOT/'runs'/('smoke' if dry else 'formal')).resolve()
    root.mkdir(parents=True,exist_ok=True)
    shared=root/'shared'
    args.code_identity=digest({str(p.relative_to(ROOT)):sha(p) for p in
        [*ROOT.glob('*.py'),*(ROOT/'src').rglob('*.py'),*(ROOT/'prompts'/'en').glob('*')]})
    args.training_package=package_identity()
    splits=bundled(DATA)
    with (root/'RUN.lock').open('a+') as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        manifest = root/'EXPERIMENT.json'
        args.screen_code = resume_code(manifest,args.code_identity,COMPATIBLE_SCREEN_CODES)
        ablations = root/'ablation'
        args.development_code = resume_code(ablations/'development'/'ANALYSIS.json', args.code_identity,
                                            {PREVIOUS_ABLATION_CODE})
        args.id300_code = resume_code(ablations/'id300'/'ANALYSIS.json', args.code_identity,
                                      {PREVIOUS_ABLATION_CODE})
        bind(manifest,dict(
            fixture=dry, model=args.model,teacher_model=args.teacher_model or args.model,
            rounds=args.rounds, package=args.training_package, code=args.screen_code, test='ID300 only'))
        physical,history=prepare_shared(shared,splits,dry)
        if not dry and args.command != 'ablate-train':
            cached = restore_id300_cache(splits['test_id300'],DATA,shared)
            print(f'ID300 numerical cache restored (new files): {cached}',flush=True)
        if args.command in ('verify','prepare'):
            print(f'Checked and staged {len(history)} Train1000 histories, Fixed20 and all physical inputs.')
            return
        api=FixtureAPI() if dry else Ark(args.env_file or (ROOT/'.env' if (ROOT/'.env').is_file() else None),
                                         args.api_interval,retry_failed=args.retry_teacher)
        test=splits['test_id300'][:2] if dry else splits['test_id300']
        try:
            with ProcessPoolExecutor(max_workers=args.cpu_workers,mp_context=get_context('spawn')) as pool:
                def factory(menu, protocol, **kwargs):
                    return work_plan(args,root,shared,splits,api,pool,history,menu,protocol,**kwargs)

                if args.command in ('ablate-train','all','smoke'):
                    development(root, factory, args.development_code)
                if args.command in ('screen','all','smoke'):
                    run_screen(args,root,shared,splits,api,pool,history,test)
                if args.command in ('ablate-id300','ablate-id300-first','ablate-id300-second','all','smoke'):
                    if not (root/'selection.json').is_file():
                        raise ValueError('Run screen to completion before ID300 ablations')
                    menu,protocol,meta,skill=load_winner(root)
                    flow=factory(menu,protocol)
                    id300(root, flow, test, meta, skill, args.id300_code,
                          first=args.command != 'ablate-id300-second',
                          second=args.command != 'ablate-id300-first')
        finally:
            api.close()


if __name__=='__main__':
    try:
        main()
    except (ValueError,RuntimeError,OSError) as error:
        raise SystemExit(f'ERROR: {error}') from error
