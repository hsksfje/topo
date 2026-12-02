"""Evolve a 64×64 SPhyR Skill from fresh trajectories and fixed20 archival evidence."""
import argparse
import csv
import hashlib
from math import isclose
import os
from pathlib import Path
from shutil import copyfile
from statistics import median

# Importing evolve also configures single-threaded BLAS before NumPy/SciPy load.
from evolve import ROOT, Runner, cpu_workers, load_cache, prepare, test, validate
from evolve import train as train_two_source
from multi_evidence.distill import CORPUS, FixedEvidence, initial, revise
from sphyr_init.data import dump, read
from sphyr_init.evolution_rules import case_id, comparison, diagnostic, summary, version_id
from sphyr_init.evolution_run import save_version
from sphyr_init.locking import LOCK_EX, LOCK_NB, atomic_replace, flock


class PeerRunner(Runner):
    """Reuse completed Uniform and bare cases from a compatible sibling branch."""
    def __init__(self,args,bundled,peer):
        super().__init__(args,bundled)
        self.peer = peer

    def evaluate(self,phase,rows,versions):
        if self.peer is not None:
            for method in versions.keys() & {'U','B'}:
                for row in rows:
                    target = self.folder(row,method)
                    source = self.peer/'cases'/case_id(row)/method
                    if ((target/'result.json').exists() or (target/'reply.json').exists()
                            or not (source/'result.json').is_file()):
                        continue
                    target.mkdir(parents=True,exist_ok=True)
                    for name in ('history.json','initial.npz','final.npz','initial.png','final.png',
                                 'prompt.txt','reply.json','result.json'):
                        if (source/name).is_file():
                            temporary = target/(name+'.reuse.tmp')
                            copyfile(source/name,temporary)
                            atomic_replace(temporary,target/name)
        return super().evaluate(phase,rows,versions)


def compatible_peer(output,peer,two_source):
    if (peer.resolve()==output.resolve() or not (peer/'CONFIG.json').is_file()
            or (peer/'MULTI_CONFIG.json').exists()!=two_source):
        return None
    return peer if (read(output/'CONFIG.json')==read(peer/'CONFIG.json')
                    and read(output/'PARTITION.json')==read(peer/'PARTITION.json')) else None


def train(runner, args, evidence, dev, meta, fixed):
    destination = runner.output/'TRAINED.json'
    if destination.exists():
        return read(destination)
    base = runner.evaluate('Train-Evidence 800', evidence, {'U': None, 'B': []})
    dump(runner.output/'distillation'/'base_summary.json', summary(base['B'], base['U']))
    initial_file = runner.output/'distillation'/'initial_rules.json'
    if initial_file.exists():
        library = read(initial_file)
    else:
        library = initial(runner, evidence, meta, base, fixed)
        dump(initial_file, library)
    if not library:
        result = dict(status='no_skill', reason='no supported initial rules')
        dump(destination, result)
        return result

    first = current = save_version(runner.output, library)
    dev_base = runner.evaluate('Train-Dev baselines and S1', dev, {'U': None, 'B': [], current: library})
    dump(runner.output/'dev_baseline.json', dict(bare=summary(dev_base['B'], dev_base['U']),
                                                initial=summary(dev_base[current], dev_base['U'])))
    parent = dev_base[current]
    tried, selected, screening = {current}, set(), []
    prior = 'B'
    for number in range(1,args.rounds+1):
        folder = runner.output/'rounds'/f'{number:02d}'
        selection = folder/'selection.json'
        if selection.exists():
            chosen = read(selection)
        else:
            chosen = diagnostic(evidence,meta,selected,base['B'],base['U'],library,limit=args.diagnostic_n)
            dump(selection,chosen)
        if not chosen:
            break
        picked = {c['case'] for c in chosen}
        selected |= picked
        batch = [row for row in evidence if case_id(row) in picked]
        trajectories = runner.evaluate(f'Round {number} · Evidence diagnosis',batch,
                                       {'U':None,'B':[],current:library})
        if prior not in trajectories:
            older_rules = read(runner.output/'versions'/prior/'rules.json')
            cached = runner.cached(batch,prior,older_rules)
            if cached:
                trajectories[prior] = cached
        patch_file = folder/'patch.json'
        if patch_file.exists():
            patch = read(patch_file)
        else:
            patch = revise(runner,folder,batch,meta,current,library,trajectories,fixed)
            dump(patch_file,patch)
        rules = patch['rules']
        candidate_id = version_id(rules)
        if candidate_id in tried:
            dump(folder/'decision.json',dict(parent_version=current,candidate_version=candidate_id,
                                            status='no_new_candidate'))
            break
        tried.add(candidate_id)
        save_version(runner.output,rules)
        candidate = runner.evaluate(f'Round {number} · Train-Dev 200',dev,{candidate_id:rules})[candidate_id]
        decision = dict(round=number,parent_version=current,candidate_version=candidate_id,
                        **comparison(candidate,parent,dev_base['U']))
        dump(folder/'decision.json',decision)
        screening.append(decision)
        if decision['passed']:
            prior = current
            current, library, parent = candidate_id, rules, candidate
        if current=='B':
            break
    result = dict(status='no_skill' if current=='B' else 'trained',initial=first,selected=current,
                  screened=len(screening),accepted=sum(r['passed'] for r in screening),screening=screening)
    dump(destination,result)
    return result


def configure(args):
    config = args.output/'MULTI_CONFIG.json'
    if not config.exists() and any((args.output/name).exists() for name in ('cases','distillation','TRAINED.json')):
        raise ValueError('Use a separate --output for the fixed20 branch')
    evidence, dev, meta = prepare(args)
    fixed = FixedEvidence(evidence,args.corpus)
    files = [Path(__file__).resolve(), Path(__file__).parent/'multi_evidence'/'distill.py']
    spec = dict(schema='sphyr-fixed20-skill-v1', evidence_sha256=fixed.sha256,
                source_audit_sha256=fixed.meta['source_audit_sha256'],
                code={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    if config.exists() and read(config)!=spec:
        raise ValueError('Output belongs to a different fixed20 corpus or implementation')
    dump(config,spec)
    return evidence,dev,meta,fixed


def report_comparison(output, baseline, splits):
    if not (output/'MULTI_CONFIG.json').is_file() or (baseline/'MULTI_CONFIG.json').exists():
        raise ValueError('Expected fixed20 output and original two-source output')
    if (read(output/'CONFIG.json') != read(baseline/'CONFIG.json')
            or read(output/'PARTITION.json') != read(baseline/'PARTITION.json')):
        raise ValueError('The branches must have the same data, solver and evolution budget')
    accept = [read(path/'ACCEPTANCE.json') for path in (baseline,output)]
    if not all(a['passed'] for a in accept):
        raise ValueError('Comparison of frozen Skills requires both Valid100 acceptances')
    lines = ['# 两来源 Skill 与固定方法证据 Skill', '',
             '两套 Skill 使用相同的训练划分、生成协议和 OC 配置。双赢和近等柔度加速相对同题 Uniform 计算。'
             '两版间的柔度和步数变化以双方都真收敛的题为样本。','',
             '| 数据集 | 两版均收敛 | 两来源双赢 | 多来源双赢 | 净增双赢 | 两来源近等加速 | 多来源近等加速 | '
             '净增近等加速 | 多来源省步中位数 | 多来源收敛柔度改善中位数 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    records = {}
    for split in splits:
        rows = []
        for path,a in zip((baseline,output),accept):
            with (path/'reports'/split/'results.csv').open(encoding='utf-8-sig',newline='') as stream:
                entries = list(csv.DictReader(stream))
            rows.append({m:{r['case']:r for r in entries if r['method']==tag}
                         for m,tag in [('U','U'),('skill',a['skill'])]})
        left,right = rows
        if (not left['skill'] or left['skill'].keys()!=right['skill'].keys() or
                left['skill'].keys()!=left['U'].keys() or left['U'].keys()!=right['U'].keys()):
            raise ValueError(f'{split}: paired results must cover the same cases')
        for key,u in left['U'].items():
            other = right['U'][key]
            values = u['Cfinal'],other['Cfinal']
            same_compliance = (isclose(*map(float,values),rel_tol=1e-9)
                               if all(values) else values[0]==values[1])
            if any(u[f]!=other[f] for f in ('status','stop_step')) or not same_compliance:
                raise ValueError(f'{split}/{key}: Uniform reference differs between the branches')
        common = [(r,right['skill'][key]) for key,r in left['skill'].items()
                  if r['status']==right['skill'][key]['status']=='converged']
        gains = [100*(1-float(b['Cfinal'])/float(a['Cfinal'])) for a,b in common]
        saves = [int(a['stop_step'])-int(b['stop_step']) for a,b in common]
        w1,w2 = (sum(r['win']=='True' for r in s['skill'].values()) for s in rows)
        f1,f2 = (sum(r['fast']=='True' for r in s['skill'].values()) for s in rows)
        lines.append(f'| {split} | {len(common)} | {w1} | {w2} | {w2-w1:+d} | {f1} | {f2} | {f2-f1:+d} | '
                     + (f'{median(saves):+g} | {median(gains):+.2f}% |' if common else '— | — |'))
        records[split] = dict(paired=len(common),cases=len(left['skill']),base_wins=w1,multi_wins=w2,
                              base_near_equal=f1,multi_near_equal=f2,
                              median_saved=median(saves) if common else None,
                              median_gain=median(gains) if common else None)
    folder = output/'reports'
    dump(folder/'FIXED20_ABLATION.json',records)
    path = folder/'FIXED20_ABLATION_zh.md'
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(path,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','train','validate','test','run','compare'))
    parser.add_argument('--output',type=Path)
    parser.add_argument('--two-source',action='store_true',help='Run the two-source control at the same 500-step cap')
    parser.add_argument('--baseline-output',type=Path,default=ROOT/'results'/'skill-evolution-two-source-500')
    parser.add_argument('--peer-output',type=Path,help='Reuse B/U results from a compatible sibling branch directory')
    parser.add_argument('--corpus',type=Path,default=CORPUS)
    workers = cpu_workers()
    parser.add_argument('--workers',type=int,default=workers,help=f'CPU solve processes (default: {workers})')
    parser.add_argument('--api-workers',type=int,default=16)
    parser.add_argument('--request-interval',type=float,default=5)
    parser.add_argument('--env-file',type=Path,default=ROOT/'.env')
    parser.add_argument('--rounds',type=int,choices=range(4),default=3)
    parser.add_argument('--diagnostic-n',type=int,default=100)
    parser.add_argument('--no-plots',action='store_true')
    parser.add_argument('--split',choices=('test_id300','test_ood300'),action='append')
    args = parser.parse_args()
    if not 1<=args.workers or (os.name=='nt' and args.workers>61) or not 1<=args.api_workers:
        parser.error('Invalid workers')
    if args.request_interval<0 or not 1<=args.diagnostic_n<=800:
        parser.error('Invalid API interval or diagnosis size')
    if args.stage=='compare' and args.two_source:
        parser.error('Compare is run from the fixed20 branch')
    args.cap = 500
    if args.output is None:
        name = 'skill-evolution-two-source-500' if args.two_source else 'skill-evolution-fixed20'
        args.output = ROOT/'results'/name
    args.output.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str((args.output/'mpl-cache').resolve()))
    with (args.output/'RUN.lock').open('a+') as lock:
        try:
            flock(lock,LOCK_EX | LOCK_NB)
        except BlockingIOError:
            parser.error(f'An experiment is already running in {args.output}')
        if args.stage=='compare':
            report_comparison(args.output,args.baseline_output,args.split or ['test_id300','test_ood300'])
            return
        if args.two_source:
            if (args.output/'MULTI_CONFIG.json').exists():
                raise ValueError('Use a different --output for the two-source control')
            evidence,dev,meta = prepare(args)
            fixed = None
        else:
            evidence,dev,meta,fixed = configure(args)
        sources = f' × {len(fixed.meta["methods"])} historical methods' if fixed is not None else ' (two-source)'
        print(f'{len(evidence)} evidence cases{sources}; {len(dev)} Dev cases; '
              f'{args.workers} CPU workers; OC cap {args.cap}',flush=True)
        if args.stage=='prepare':
            return
        peer_path = args.peer_output or (ROOT/'results'/'skill-evolution-fixed20' if args.two_source else args.baseline_output)
        peer = compatible_peer(args.output,peer_path,args.two_source)
        if peer is not None:
            print(f'Reusing matching completed Uniform / bare SPhyR cases from {peer}',flush=True)
        runner = PeerRunner(args,load_cache(),peer)
        interrupted = True
        try:
            if args.stage in ('train','run'):
                if fixed is None:
                    state = train_two_source(runner,args,evidence,dev,meta)
                else:
                    state = train(runner,args,evidence,dev,meta,fixed)
                print(f"Training: {state['status']}; {state.get('accepted',0)} accepted updates",flush=True)
            if args.stage in ('validate','run'):
                accepted = validate(runner)
                if accepted['passed'] and fixed is not None:
                    dump(args.output/'frozen'/'MULTI_CONFIG.json',read(args.output/'MULTI_CONFIG.json'))
                print(f"Valid100: {'passed' if accepted['passed'] else 'did not pass'}",flush=True)
                if args.stage=='run' and accepted['passed']:
                    test(runner,args)
            if args.stage=='test':
                test(runner,args)
            interrupted = False
        finally:
            runner.close(interrupted)


if __name__=='__main__':
    main()
