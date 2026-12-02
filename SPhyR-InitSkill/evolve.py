"""Distill and evolve a SPhyR warm-start Skill on the official META64 dataset."""
import argparse
import hashlib
import os
from pathlib import Path

# A pool of single-threaded sparse solves avoids nested BLAS oversubscription.
for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
                 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

from benchmark import load_cache
from sphyr_init.data import DATA, ROOT, SPLITS, cases, dump, read
from sphyr_init.evolution_rules import case_id, comparison, diagnostic, partition, summary, version_id
from sphyr_init.evolution_run import Runner, build_initial, cpu_workers, metrics_report, propose_patch, save_version
from sphyr_init.locking import LOCK_EX, LOCK_NB, flock
from sphyr_init.model import MODEL


def ids(rows):
    return [case_id(row) for row in rows]


def prepare(args):
    manifest = read(DATA/'BUNDLE.json')
    if manifest['counts'] != SPLITS:
        raise ValueError('Unexpected META64 bundle split sizes')
    for file, expected in manifest['files'].items():
        if Path(file).name != file or hashlib.sha256((DATA/file).read_bytes()).hexdigest() != expected:
            raise ValueError(f'META64 file hash mismatch: {file}')
    sources = {str(file.relative_to(ROOT)): hashlib.sha256(file.read_bytes()).hexdigest()
               for file in [Path(__file__).resolve(), *sorted((ROOT/'sphyr_init').glob('*.py'))]}
    config = dict(dataset=manifest['dataset'], files=manifest['files'], sources=sources, cap=args.cap,
                  model=MODEL, effort='low', workers_protocol='single-threaded CPU SuperLU',
                  rounds=args.rounds, diagnostic_n=args.diagnostic_n)
    path = args.output/'CONFIG.json'
    if path.exists() and config != read(path):
        raise ValueError('Output is locked to different data, code or experiment options. Use a new --output.')
    dump(path, config)
    splits = {split: cases(split) for split in SPLITS}
    all_rows = [row for rows in splits.values() for row in rows]
    if len(set(ids(all_rows))) != len(all_rows):
        raise ValueError('META64 split manifests contain duplicate task keys')
    evidence, dev, meta = partition(splits['train1000'])
    if len(evidence) != 800 or len(dev) != 200:
        raise ValueError('Train1000 partition sizes are incorrect')
    path = args.output/'PARTITION.json'
    split = dict(evidence=ids(evidence), dev=ids(dev), physical_profiles=meta)
    if path.exists() and read(path) != split:
        raise ValueError('Existing training partition differs')
    if not path.exists():
        dump(path, split)
    return evidence, dev, meta


def train(runner, args, evidence, dev, meta):
    destination = runner.output/'TRAINED.json'
    if destination.exists():
        return read(destination)
    base = runner.evaluate('Train-Evidence 800', evidence, {'U': None, 'B': []})
    dump(runner.output/'distillation'/'base_summary.json', summary(base['B'], base['U']))
    initial_file = runner.output/'distillation'/'initial_rules.json'
    if initial_file.exists():
        library = read(initial_file)
    else:
        library = build_initial(runner, evidence, meta, base)
        dump(initial_file, library)
    if not library:
        result = dict(status='no_skill', reason='no supported initial rules')
        dump(destination, result)
        return result

    initial = current = save_version(runner.output, library)
    dev_base = runner.evaluate('Train-Dev baselines and S1', dev, {'U': None, 'B': [], current: library})
    dump(runner.output/'dev_baseline.json', dict(bare=summary(dev_base['B'], dev_base['U']),
                                                initial=summary(dev_base[current], dev_base['U'])))
    parent_results = dev_base[current]
    all_previous, selected, screening = set(), set(), []
    previous_version = 'B'
    for number in range(1, args.rounds+1):
        folder = runner.output/'rounds'/f'{number:02d}'
        selection = folder/'selection.json'
        if selection.exists():
            chosen = read(selection)
        else:
            chosen = diagnostic(evidence, meta, selected, base['B'], base['U'],
                                library, limit=args.diagnostic_n)
            dump(selection, chosen)
        if not chosen:
            break
        pick = {c['case'] for c in chosen}
        selected |= pick
        batch = [row for row in evidence if case_id(row) in pick]
        variants = {'U': None, 'B': [], current: library}
        trajectories = runner.evaluate(f'Round {number} · Evidence diagnosis', batch, variants)
        if previous_version not in variants:
            older_rules = read(runner.output/'versions'/previous_version/'rules.json')
            cached = runner.cached(batch, previous_version, older_rules)
            if cached:
                trajectories[previous_version] = cached
        patch_file = folder/'patch.json'
        if patch_file.exists():
            patch = read(patch_file)
        else:
            patch = propose_patch(runner, folder, batch, meta, current, library, trajectories)
            dump(patch_file, patch)
        candidate_rules = patch['rules']
        candidate_id = version_id(candidate_rules)
        if candidate_id == current or candidate_id in all_previous:
            dump(folder/'decision.json', dict(parent=current, candidate=candidate_id, status='no_new_candidate'))
            break
        all_previous.add(candidate_id)
        save_version(runner.output, candidate_rules)
        candidate = runner.evaluate(f'Round {number} · Train-Dev 200', dev, {candidate_id: candidate_rules})[candidate_id]
        decision = comparison(candidate, parent_results, dev_base['U'])
        record = dict(round=number, parent_version=current, candidate_version=candidate_id, **decision)
        dump(folder/'decision.json', record)
        screening.append(record)
        if decision['passed']:
            previous_version = current
            current, library, parent_results = candidate_id, candidate_rules, candidate

    result = dict(status='no_skill' if current == 'B' else 'trained', initial=initial,
                  selected=current, screened=len(screening),
                  accepted=sum(r['passed'] for r in screening), screening=screening)
    dump(destination, result)
    return result


def validate(runner):
    path = runner.output/'ACCEPTANCE.json'
    if path.exists():
        return read(path)
    trained_path = runner.output/'TRAINED.json'
    if not trained_path.exists():
        raise ValueError('Run train before Valid100 acceptance')
    trained = read(trained_path)
    if trained['status'] != 'trained':
        return dict(passed=False, reason='no supported Skill to validate')
    skill = trained['selected']
    library = read(runner.output/'versions'/skill/'rules.json')
    versions = {'U': None, 'B': [], skill: library}
    evaluated = runner.evaluate('Valid100 independent acceptance', cases('valid100'), versions)
    acceptance = dict(skill=skill, **comparison(evaluated[skill], evaluated['B'], evaluated['U']))
    if acceptance['passed']:
        frozen = runner.output/'frozen'
        dump(frozen/'rules.json', library)
        dump(frozen/'CONFIG.json', read(runner.output/'CONFIG.json'))
        (frozen/'SKILL.md').write_text((runner.output/'versions'/skill/'SKILL.md').read_text(encoding='utf-8'),
                                      encoding='utf-8')
    dump(path, acceptance)
    return acceptance


def test(runner, args):
    path = runner.output/'ACCEPTANCE.json'
    if not path.exists() or not read(path)['passed']:
        raise ValueError('ID300/OOD300 require a successful Valid100 acceptance')
    acceptance = read(path)
    library = read(runner.output/'frozen'/'rules.json')
    skill = version_id(library)
    if skill != acceptance['skill']:
        raise ValueError('Frozen Skill identity changed')
    for split in args.split or ['test_id300', 'test_ood300']:
        rows = cases(split)
        results = runner.evaluate(split, rows, {'U': None, 'B': [], skill: library})
        if not args.no_plots:
            runner.plots(rows, results)
        metrics_report(runner, split, rows, results, skill, not args.no_plots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_workers = cpu_workers()
    parser.add_argument('stage', choices=['prepare', 'train', 'validate', 'test', 'run'])
    parser.add_argument('--output', type=Path, default=ROOT/'results'/'skill-evolution')
    parser.add_argument('--workers', type=int, default=default_workers,
                        help=f'parallel CPU solve processes (detected default: {default_workers})')
    parser.add_argument('--api-workers', type=int, default=16)
    parser.add_argument('--request-interval', type=float, default=5)
    parser.add_argument('--env-file', type=Path, default=ROOT/'.env')
    parser.add_argument('--rounds', type=int, choices=range(4), default=3)
    parser.add_argument('--diagnostic-n', type=int, default=100)
    parser.add_argument('--cap', type=int, default=2000)
    parser.add_argument('--split', choices=['test_id300', 'test_ood300'], action='append')
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    if (not 1 <= args.workers or (os.name == 'nt' and args.workers > 61)
            or args.api_workers < 1 or args.request_interval < 0 or not 1 <= args.diagnostic_n <= 800
            or not 0 <= args.cap <= 2000):
        parser.error('Invalid workers, API settings, diagnosis size or OC cap')
    if args.cap != 2000 and args.stage in ('validate', 'test', 'run'):
        parser.error('Independent acceptance and testing require the original 2000-step cap')
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str((args.output/'mpl-cache').resolve()))
    with (args.output/'RUN.lock').open('a+') as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            parser.error(f'An experiment is already running in {args.output}')
        evidence, dev, meta = prepare(args)
        print(f'Train-Evidence {len(evidence)}, Train-Dev {len(dev)}, CPU workers {args.workers}', flush=True)
        if args.stage == 'prepare':
            return
        runner = Runner(args, load_cache())
        interrupted = True
        try:
            if args.stage in ('train', 'run'):
                trained = train(runner, args, evidence, dev, meta)
                print(f"Training status: {trained['status']}; accepted {trained.get('accepted',0)} updates", flush=True)
            if args.stage in ('validate', 'run'):
                result = validate(runner)
                print(f"Valid100: {'passed' if result['passed'] else 'did not pass'}", flush=True)
                if args.stage == 'run' and result['passed']:
                    test(runner, args)
            if args.stage == 'test':
                test(runner, args)
            interrupted = False
        finally:
            runner.close(interrupted)


if __name__ == '__main__':
    main()
