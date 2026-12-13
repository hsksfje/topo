#!/usr/bin/env python3
"""Train1000 history → fixed Train200 Skill iteration → independent evaluation."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from difflib import unified_diff
from multiprocessing import get_context
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'
sys.path.insert(0, str(ROOT/'src'))
for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
                 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

from dataset import bundled, disjoint, install_reference_cache, manifest, materialize
from distill import SLOTS, text_file
from experiment import ALL_ARMS, evaluate_case
from evolution import audit_alternatives
from initskill.methods.report07_complete_v1.common import MODEL, digest, dump, read, sha
from locking import LOCK_EX, LOCK_NB, flock
from numerics import CAP, NUMERICAL_ERRORS, PREFIX, PROTOCOL, prepare
from provider import Ark
from results import convergence_cost, report, uniform_gate
from migration import import_previous
from resume_return import archive_configuration, restore_return
from skill_updates import condense, historical, live_evidence, propose, summaries, train_panel, write_version

COMMANDS = ('verify', 'prepare', 'precompute', 'migrate', 'train-baselines', 'initial', 'evolve', 'test', 'all', 'smoke')


def bind(file, value):
    if file.is_file():
        if read(file) != value:
            raise ValueError(f'Inputs or settings changed: {file}. Use a new --out directory.')
    else:
        dump(file, value)
    return value


def worker_default():
    count = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    limit = Path('/sys/fs/cgroup/cpu.max')
    if limit.is_file():
        quota, period = limit.read_text().strip().split()
        if quota != 'max':
            count = min(count, max(1, int(quota) // int(period)))
    return min(count, 61) if sys.platform == 'win32' else count


class Workflow:
    def __init__(self, args, config, splits, out, api=None, cpu_pool=None):
        self.args, self.config, self.out, self.api, self.cpu_pool = args, config, out, api, cpu_pool
        self.smoke = config['fixture']
        self.train = splits['train1000'][:2] if self.smoke else splits['train1000']
        self.valid = splits['valid100'][:2] if self.smoke else splits['valid100']
        self.panel, self.quotas = train_panel(self.train, 2 if self.smoke else 200, config['seed'])
        self.bundled_data = out/'physical'/'bundled'
        prompts = ROOT/'prompts'/config['language']
        self.prompts = {key: (prompts/file).read_text(encoding='utf-8') for key, file in
                        [('generate', 'generate.txt'), ('evidence', 'evidence.txt'),
                         ('update', 'update.txt'), ('condense', 'condense.txt'), ('template', 'Skill.template.md'),
                         ('repair_lessons', 'repair_lessons.txt'), ('repair_patch', 'repair_patch.txt')]}
        self.history = {}

    def prepare(self):
        materialize(self.train + self.valid, DATA/'physical.zip', self.bundled_data)
        bind(self.out/'train'/'PANEL.json', dict(seed=self.config['seed'], quotas=self.quotas,
                                                cases=[r['group_id'] for r in self.panel]))
        if not self.smoke:
            restored = install_reference_cache({'train': self.panel, 'valid': self.valid},
                                               DATA/'reference_cache.zip', self.out, PROTOCOL)
            if restored:
                print(f'Reused {restored} bundled reference fields.', flush=True)
        file = self.out/'train'/'HISTORY.json'
        if not file.is_file():
            bind(file, historical(DATA/'historical_train.zip', self.train, self.bundled_data))
        self.history = {r['case_id']: r for r in read(file)}
        if list(self.history) != [r['task_key'] for r in self.train]:
            raise ValueError('Prepared history does not match Train1000')
        print(f'Prepared {len(self.history)} archived cases and locked {len(self.panel)} panel cases.',
              flush=True)

    def precompute(self):
        self.prepare()
        jobs = [('train', row) for row in self.panel] + [('valid', row) for row in self.valid]
        pending = {
            self.cpu_pool.submit(prepare, row, self.bundled_data,
                                 self.out/stage/'cases'/row['source_task_id']): (stage, row['task_key'])
            for stage, row in jobs
        }
        results = {}
        for n, future in enumerate(as_completed(pending), 1):
            stage, case = pending[future]
            try:
                reference = future.result()
                results[case] = dict(split=stage, sha256=reference['sha256'])
            except NUMERICAL_ERRORS as exc:
                results[case] = dict(split=stage, error=str(exc))
            if n % 25 == 0 or n == len(jobs):
                print(f'Reference cache: {n}/{len(jobs)}', flush=True)
        dump(self.out/'REFERENCES.json', dict(cases=results,
                                             errors=sum('error' in v for v in results.values())))

    def numerical(self, fn, *args):
        return self.cpu_pool.submit(fn, *args).result()

    def rollout(self, stage, rows, arms, version=None, *, data=None):
        folder = self.out/stage
        folder.mkdir(parents=True, exist_ok=True)
        instruction = version['text'] if version else None
        data = data or self.bundled_data
        results = {}

        def work(row):
            return evaluate_case(row, data, folder, self.api, self.prompts, self.config['cap'],
                                 arms, instruction,
                                 variants={a: instruction for a in arms if version and a == version['name']},
                                 numerical=self.numerical, model_id=self.config['model'],
                                 selection_step=self.config['selection_step'])

        with ThreadPoolExecutor(max_workers=min(self.args.case_workers, len(rows))) as pool:
            jobs = {pool.submit(work, row): row['task_key'] for row in rows}
            for n, future in enumerate(as_completed(jobs), 1):
                results[jobs[future]] = future.result()
                if n % 10 == 0 or n == len(jobs):
                    print(f'{stage} {",".join(arms)}: {n}/{len(jobs)}', flush=True)
        return [result for row in rows for result in results[row['task_key']]]

    def gate(self, phase, candidate, parent, reference):
        result = self.rollout('valid', self.valid, (candidate['name'],), candidate)
        decision = uniform_gate(result, self.uniform, reference, [r['task_key'] for r in self.valid],
                                self.config['min_coverage'])
        decision.update(phase=phase, candidate=candidate['name'], parent=parent['name'], fixture=self.smoke)
        folder = self.out/'versions'/candidate['name']
        bind(folder/'GATE.json', decision)
        comparisons = [(candidate['name'], 'uniform'), (candidate['name'], parent['name'])]
        report(folder, result+reference+self.uniform, (candidate['name'], parent['name'], 'uniform'),
               'validation', dict(skill_sha256=candidate['sha256'], phase=phase),
               self.config['min_coverage'], comparisons=comparisons)
        print(f"{phase} {candidate['name']}: {'PASS' if decision['passed'] else 'FAIL'} "
              f"(Uniform C501 change={decision['vs_uniform']['mean_relative_compliance_change_pct']}, "
              f"parent cost delta={decision['vs_parent']['mean_convergence_cost_delta']})", flush=True)
        return decision, result

    def version(self, name, rules):
        return write_version(self.out/'versions'/name, name, self.prompts['template'], rules)

    def distill_evidence(self, folder, phase, evidence):
        bind(folder/'PAIRED.json', evidence)
        migration = self.out/'MIGRATION.json'
        legacy_folder = legacy_model = None
        if migration.is_file():
            info = read(migration)
            if info.get('source_schema') == 5:
                legacy_folder = Path(info['source'])/folder.relative_to(self.out)
                legacy_model = info.get('source_teacher_model')
        repair = self.prompts['repair_lessons']
        raw = summaries(self.api, folder, self.prompts['evidence'], repair,
                        self.config['teacher_model'], phase, evidence, self.args.teacher_workers,
                        legacy_folder=legacy_folder, legacy_model=legacy_model)
        return condense(self.api, folder, self.prompts['condense'], repair, self.config['teacher_model'],
                        phase, raw, evidence, self.args.teacher_workers)

    def try_round(self, phase, parent, reference, evidence, rejected, *, history=None):
        evidence_folder = self.out/'evidence'/phase
        resume = self.out/'RETURN_RESUME.json'
        returned = read(resume)['versions'] if resume.exists() else {}
        lessons = None
        for attempt in (1, 2):
            name = f'{phase.lower()}_{attempt}'
            folder = self.out/'versions'/name
            if name in returned:
                info = read(folder/'VERSION.json')
                patch = read(folder/'PATCH.json')
                if (patch['parent_version'], patch['parent_sha256']) != (parent['name'], parent['sha256']):
                    raise ValueError(f'Returned {name} has a different parent under the resumed protocol')
                candidate = self.version(name, info['rules'])
                if candidate['sha256'] != returned[name]:
                    raise ValueError(f'Returned Skill changed: {name}')
                print(f'Revalidating returned {name} with C{self.config["selection_step"]}.', flush=True)
            else:
                if lessons is None:
                    if history is not None:
                        live = self.distill_evidence(evidence_folder/'closed_loop', 'P0_CLOSED_LOOP', evidence)
                        archival = self.distill_evidence(evidence_folder/'history', 'P0_HISTORY', history)
                        lessons = ([dict(item, evidence_source='train200_closed_loop') for item in live]
                                   + [dict(item, evidence_source='train1000_history') for item in archival])
                        evidence = evidence + history
                    else:
                        lessons = self.distill_evidence(evidence_folder, phase, evidence)
                rules = propose(self.api, folder, self.prompts['update'], self.prompts['repair_patch'],
                                self.config['teacher_model'], phase, name, parent, lessons, evidence, rejected)
                candidate = self.version(name, rules)
            if candidate['sha256'] == parent['sha256']:
                bind(folder/'NO_CHANGE.json', dict(phase=phase, parent=parent['name']))
                print(f'{phase}: teacher returned no distinct change.', flush=True)
                break
            patch_sha = sha(folder/'PATCH.json')
            diff = unified_diff(parent['text'].splitlines(keepends=True),
                                candidate['text'].splitlines(keepends=True),
                                fromfile=parent['name'], tofile=name)
            text_file(folder/'Skill.diff', ''.join(diff))
            already_rejected = any(r['skill_sha256'] == candidate['sha256'] for r in rejected)
            if already_rejected:
                bind(folder/'DUPLICATE.json', dict(phase=phase, skill_sha256=candidate['sha256']))
                break
            decision, result = self.gate(phase, candidate, parent, reference)
            if decision['passed'] or self.smoke:
                return candidate, result
            # Only aggregate validation information goes back to the teacher.
            rejected.append(dict(skill_sha256=candidate['sha256'], patch_sha256=patch_sha,
                                 operations=read(folder/'PATCH.json')['operations'], decision=decision))
        return None, None

    def audit_train_candidates(self, bare, s0):
        file = self.out/'train'/'baselines'/'LOSER_AUDIT.json'
        if file.is_file():
            return read(file)

        def winning_c30(result):
            return next((c['prefix'].get('C30') for c in result.get('candidates', [])
                         if c['index'] == result.get('winner')), None)

        selected = []
        for row in self.panel:
            key = row['task_key']
            current, baseline = s0[key], bare[key]
            short, control = winning_c30(current), winning_c30(baseline)
            delta = convergence_cost(current) - convergence_cost(baseline)
            if short is not None and control is not None and short < control and delta > 0:
                selected.append((delta, key, row))
        selected.sort(key=lambda item: (-item[0], item[1]))
        jobs = {}
        for _, key, row in selected[:6]:
            case = self.out/'train'/'cases'/row['source_task_id']
            jobs[key] = self.cpu_pool.submit(audit_alternatives, row, self.bundled_data, case,
                                             s0[key], self.config['cap'])
        output = {key: future.result() for key, future in jobs.items()}
        bind(file, output)
        return output

    def train_baselines(self):
        self.prepare()
        s0 = self.version('s0', {slot: [] for slot in SLOTS})
        bare = self.rollout('train', self.panel, ('llm_fe',))
        fixed = self.rollout('train', self.panel, ('s0',), s0)
        folder = self.out/'train'/'baselines'
        folder.mkdir(exist_ok=True)
        report(folder, bare+fixed, ('llm_fe', 's0'), 'train', dict(skill_sha256=s0['sha256']),
               self.config['min_coverage'], comparisons=[('s0', 'llm_fe')])
        return s0, {r['case']: r for r in bare}, {r['case']: r for r in fixed}

    def initial(self):
        s0, bare, train_s0 = self.train_baselines()
        evidence = list(live_evidence(self.panel, self.history, bare, train_s0))
        audits = self.audit_train_candidates(bare, train_s0)
        for item in evidence:
            if item['case_id'] in audits:
                item['offline_s0_candidate_audit'] = audits[item['case_id']]
        self.uniform = self.rollout('valid', self.valid, ('uniform',))
        self.rollout('valid', self.valid, ('llm_fe',))
        reference = self.rollout('valid', self.valid, ('s0',), s0)
        rejected = []
        candidate, valid = self.try_round('P0', s0, reference, evidence, rejected,
                                          history=list(self.history.values()))
        bind(self.out/'INITIAL.json', dict(selected=candidate['name'] if candidate else None,
                                          rejected=rejected, fixture=self.smoke))
        return candidate, valid, rejected, bare, train_s0

    def evolve(self):
        current, valid, rejected, bare, train_s0 = self.initial()
        if current is None:
            print('P0 did not pass. Retained S0 and the Train200 baseline evidence.', flush=True)
            return False
        current_results = self.train_version(current, bare)
        parent_results = train_s0
        for index in range(1, self.config['rounds'] + 1):
            phase = f'R{index}'
            evidence = list(live_evidence(self.panel, self.history, bare, current_results, parent_results))
            candidate, candidate_valid = self.try_round(phase, current, valid, evidence, rejected)
            if candidate is None:
                break
            parent_results = current_results
            current, valid = candidate, candidate_valid
            current_results = self.train_version(current, bare)
        target = self.out/'skill'/'Skill.md'
        if target.is_file() and sha(target) != current['sha256']:
            raise ValueError('Previously frozen Skill differs from the final accepted version')
        if not target.is_file():
            text_file(target, current['text'])
        gate = self.out/'versions'/current['name']/'GATE.json'
        bind(target.parent/'FROZEN.json', dict(version=current['name'], skill_sha256=current['sha256'],
                                             gate_sha256=sha(gate), fixture=self.smoke))
        print(f"Frozen Skill: {current['name']} at {target}", flush=True)
        return True

    def train_version(self, version, bare):
        results = self.rollout('train', self.panel, (version['name'],), version)
        folder = self.out/'versions'/version['name']/'train'
        folder.mkdir(exist_ok=True)
        report(folder, results+list(bare.values()), (version['name'], 'llm_fe'), 'train',
               dict(skill_sha256=version['sha256']), self.config['min_coverage'],
               comparisons=[(version['name'], 'llm_fe')])
        return {r['case']: r for r in results}

    def test(self, rows, data, hashes):
        file = self.out/'skill'/'Skill.md'
        frozen = read(file.parent/'FROZEN.json')
        gate = self.out/'versions'/frozen['version']/'GATE.json'
        if (sha(file) != frozen['skill_sha256'] or sha(gate) != frozen['gate_sha256']
                or frozen['fixture'] != self.smoke
                or (not self.smoke and not read(gate)['passed'])):
            raise ValueError('Frozen Skill or validation identity is invalid')
        stage = 'test_id300' if hashes.get('historical_id300') else 'test'
        bind(self.out/stage/'EVALUATION.json', dict(**hashes, skill_sha256=frozen['skill_sha256']))
        version = dict(name=frozen['version'], text=file.read_text(encoding='utf-8'))
        result = self.rollout(stage, rows, ALL_ARMS, version, data=data)
        report(self.out/stage, result, ALL_ARMS, stage, {**frozen, **hashes},
               self.config['min_coverage'])


def args_parser():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=COMMANDS)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--env-file', type=Path)
    parser.add_argument('--language', choices=('en', 'zh'))
    parser.add_argument('--model', help='Generation model; migration defaults to the source model')
    parser.add_argument('--teacher-model')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--rounds', type=int, choices=range(5))
    parser.add_argument('--selection-step', type=int, choices=range(PREFIX+1),
                        help='Ranking metric C_k. Candidate FE feedback still uses 30 steps.')
    parser.add_argument('--from-old', type=Path, help='Schema-3 to schema-6 source directory for migrate')
    parser.add_argument('--min-coverage', type=float)
    parser.add_argument('--cpu-workers', '--workers', type=int, default=worker_default())
    parser.add_argument('--case-workers', type=int)
    parser.add_argument('--teacher-workers', type=int, default=4)
    parser.add_argument('--api-interval', type=float, default=3.)
    parser.add_argument('--retry-teacher', action='store_true')
    parser.add_argument('--resume-archive', type=Path)
    parser.add_argument('--resume-path-cache', type=Path)
    parser.add_argument('--historical-id300', action='store_true')
    parser.add_argument('--test-manifest', type=Path)
    test_inputs = parser.add_mutually_exclusive_group()
    test_inputs.add_argument('--test-physical', type=Path)
    test_inputs.add_argument('--test-root', type=Path)
    args = parser.parse_args()
    if args.case_workers is None:
        args.case_workers = max(8, args.cpu_workers * 2)
    if min(args.cpu_workers, args.case_workers, args.teacher_workers) < 1 or args.api_interval < 0:
        parser.error('Worker counts must be positive and the API interval nonnegative')
    if bool(args.test_manifest) != bool(args.test_physical or args.test_root):
        parser.error('Provide --test-manifest along with --test-physical or --test-root')
    if args.historical_id300 and args.test_manifest:
        parser.error('Select either the bundled ID300 or an independent manifest')
    if args.command == 'test' and not (args.test_manifest or args.historical_id300):
        parser.error('Formal evaluation requires an independent test manifest and physical inputs')
    if (args.command == 'migrate') != bool(args.from_old):
        parser.error('migrate requires --from-old and a new --out directory')
    if args.command == 'migrate' and args.out is None:
        parser.error('migrate requires --out')
    return args


def configure(args, out, smoke):
    file = out/'RUN.json'
    prior = read(file) if file.is_file() else {}
    model = args.model or prior.get('model', MODEL)
    defaults = dict(language='en', teacher_model=model, seed=20261209, rounds=4,
                    min_coverage=.90, selection_step=PREFIX)
    values = {key: getattr(args, key) if getattr(args, key) is not None else prior.get(key, default)
              for key, default in defaults.items()}
    if not 0 < values['min_coverage'] <= 1:
        raise ValueError('Invalid predeclared validation thresholds')
    paths = [*ROOT.glob('*.py'), *(ROOT/'src').rglob('*.py'),
             *(ROOT/'prompts'/values['language']).glob('*')]
    return bind(file, dict(schema=6, gate='uniform-compliance-and-budget-convergence', fixture=smoke, cap=32 if smoke else CAP, model=model,
                           protocol=PROTOCOL.json(), bundle=sha(DATA/'SHA256.json'),
                           code=digest({str(p.relative_to(ROOT)): sha(p) for p in paths if p.is_file()}),
                           **values))


def test_inputs(args, splits, out, smoke):
    if smoke:
        rows = splits['test_id300'][:2]
        data = out/'physical'/'smoke_test'
        materialize(rows, DATA/'physical.zip', data)
        return rows, data, dict(fixture=True)
    if args.historical_id300:
        rows = splits['test_id300']
        data = out/'physical'/'historical_id300'
        materialize(rows, DATA/'physical.zip', data)
        return rows, data, dict(historical_id300=True,
                                manifest_sha256=sha(DATA/'manifests'/'test_id300.jsonl'))
    rows = manifest(args.test_manifest, 300)
    disjoint(rows, sum(splits.values(), []), 'independent test')
    data = args.test_root.resolve() if args.test_root else out/'physical'/'independent'
    if args.test_physical:
        materialize(rows, args.test_physical, data)
    else:
        verify_files(rows, data)
    return rows, data, dict(manifest_sha256=sha(args.test_manifest),
                            physical_identity=digest([row['assets'] for row in rows]))


def verify_files(rows, data):
    for row in rows:
        for key in ('forces', 'normals', 'target_vf'):
            asset = row['assets'][key]
            path = (data/asset['path']).resolve()
            if not path.is_relative_to(data) or not path.is_file() or sha(path) != asset['sha256']:
                raise ValueError(f"Missing or mismatched test physical input: {asset['path']}")


def main():
    args = args_parser()
    smoke = args.command == 'smoke'
    out = (args.out or ROOT/'runs'/('smoke' if smoke else 'main')).resolve()
    out.mkdir(parents=True, exist_ok=True)
    splits = bundled(DATA)
    with (out/'RUN.lock').open('a+') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        if args.command == 'verify':
            materialize(sum(splits.values(), []), DATA/'physical.zip', out/'physical'/'bundled')
            print('Verified bundled manifests and physical input hashes.')
            return
        if args.command == 'migrate':
            source = args.from_old.resolve()
            if (source == out or source.is_relative_to(out) or out.is_relative_to(source)):
                raise ValueError('Use separate legacy and destination run directories')
            with (source/'RUN.lock').open('r+b') as old_lock:
                flock(old_lock, LOCK_EX | LOCK_NB)
                previous = read(source/'RUN.json')
                for key in ('model', 'language', 'teacher_model', 'seed', 'rounds', 'min_coverage', 'selection_step'):
                    if getattr(args, key) is None:
                        setattr(args, key, previous.get(key))
                config = configure(args, out, smoke)
                flow = Workflow(args, config, splits, out)
                flow.prepare()
                imported = import_previous(source, out, flow.valid, config, flow.prompts, panel=flow.panel)
                print(f'Migration complete: Valid {imported["valid_rollouts"]}, '
                      f'Train {imported["train_rollouts"]}. See {out/"MIGRATION.json"}.', flush=True)
            return
        if args.resume_archive:
            _, archived = archive_configuration(args.resume_archive)
            for key in ('model', 'language', 'teacher_model', 'seed', 'rounds', 'min_coverage'):
                if getattr(args, key) is None:
                    setattr(args, key, archived.get(key))
        config = configure(args, out, smoke)
        if args.command == 'prepare':
            Workflow(args, config, splits, out).prepare()
            return
        if args.command == 'precompute':
            with ProcessPoolExecutor(max_workers=args.cpu_workers, mp_context=get_context('spawn')) as pool:
                Workflow(args, config, splits, out, cpu_pool=pool).precompute()
            return
        test = test_inputs(args, splits, out, smoke) if smoke or args.test_manifest or args.historical_id300 else None
        if smoke:
            from smoke_fixture import DryAPI
            api = DryAPI()
        else:
            env = args.env_file or (ROOT/'.env' if (ROOT/'.env').is_file() else None)
            if env is None and not (os.environ.get('MODEL_API_KEY') or os.environ.get('ARK_API_KEY')):
                raise ValueError('Ark credentials unavailable. Set MODEL_API_KEY or supply --env-file.')
            api = Ark(env, args.api_interval, retry_failed=args.retry_teacher)
        try:
            print(f'CPU workers={args.cpu_workers}, case workers={args.case_workers}, '
                  f'teacher workers={args.teacher_workers}', flush=True)
            with ProcessPoolExecutor(max_workers=args.cpu_workers,
                                     mp_context=get_context('spawn')) as pool:
                flow = Workflow(args, config, splits, out, api, pool)
                if args.resume_archive:
                    flow.prepare()
                    restore_return(flow, args.resume_archive.resolve(),
                                   args.resume_path_cache.resolve() if args.resume_path_cache else None)
                if args.command == 'train-baselines':
                    flow.train_baselines()
                elif args.command == 'initial':
                    flow.initial()
                elif args.command == 'test':
                    flow.test(*test)
                elif flow.evolve():
                    if test:
                        flow.test(*test)
                    elif args.command == 'all':
                        print('Skill frozen. Run test with an independent manifest and physical inputs.')
        finally:
            api.close()


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f'ERROR: {exc}') from exc
