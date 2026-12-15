"""Sample initial designs and evaluate with the existing C04 FE/OC kernel."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from statistics import mean
import time
from zipfile import ZipFile

import numpy as np
from scipy import ndimage
import torch

from .data import ID, RESEARCH, centers, conditions, dump, fingerprint, physical_identity, read_json, sha, source_fingerprint, stage
from .model import Diffusion, condition_batch, make_models
from .train import load_weights, require_identity, rng

from initskill.methods.report07_complete_v1 import engine
from initskill.methods.trajectory_corpus50_v1.solver import SIMP
from initskill.methods.report07_complete_v1.actions import fixed, project
from initskill.methods.report07_complete_v1.common import npz
from numerics import CAP, COARSE_WEIGHT, NUMERICAL_ERRORS, PROTOCOL, path, prepare
from run_fixed_controls import save_design
from fusion import C30

ID_RUN = ID / 'runs/trajectory_v1_api_formal_20261210/id300/cases'
OOD_RUN = RESEARCH / 'output/ood300_FULL_all_methods_20261214.zip'
FIELDS = ('split', 'task_key', 'group_id', 'method', 'status', 'error', 'stop_step', 'T500', 'delta_T500',
          'C0', 'C500', 'compliance_gain_pct', 'raw_vfe_pct', 'connected_load_fraction',
          'initialization_FE', 'solve_FE', 'total_FE', 'total_eqfe', 'budget_converged',
          'initialization_seconds', 'solve_seconds', 'total_seconds', 'source')


class Predictor:
    def __init__(self, checkpoint, device, *, allow_smoke=False):
        artifact = load_weights(checkpoint)
        if not artifact['deployable'] and not allow_smoke:
            raise ValueError('Evaluation requires a frozen full-Train1000 model')
        self.config = artifact['config']
        self.ncf, self.network = make_models(self.config, device)
        for model, name in ((self.ncf, 'ncf'), (self.network, 'network')):
            model.load_state_dict(artifact[name])
            model.eval()
        self.device = device
        self.schedule = Diffusion(self.config['diffusion_steps'], device)

    @torch.inference_mode()
    def sample(self, row, physics):
        key = f'{self.config["seed"]}:{row["task_key"]}'
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')
        features = condition_batch([physics], self.device)
        latent = self.schedule.sample(self.network, features, self.config['latent'], rng(self.device, seed))
        coords = torch.as_tensor(centers(row['nx'], row['ny']), device=self.device)
        raw = self.ncf.decode(coords, latent, chunk=2048)[0].cpu().numpy().astype(np.float64)
        if not np.isfinite(raw).all():
            raise ValueError('Decoded non-finite density')
        return raw, seed


def connectivity(model, physical_density):
    """Fraction of load nodes adjacent to a material component touching support."""
    grid = physical_density.reshape((model.ny, model.nx), order='F') >= .5
    components, _ = ndimage.label(grid, structure=np.ones((3, 3), dtype=int))
    labels = components.ravel(order='F')
    support_cells = np.isin(model.cells, model.fixed // 2).any(axis=1)
    supported = np.unique(labels[support_cells])
    supported = supported[supported != 0]
    nodes = np.unique(model.cells[np.isin(labels, supported)])
    loaded = np.flatnonzero(np.any(model.force.reshape(-1, 2) != 0, axis=1))
    return float(np.isin(loaded, nodes).mean())


def generate(predict, row, root, case):
    record = case / 'candidate.json'
    fields = case / 'initializer.npz'
    if record.is_file():
        restored = read_json(record)
        if restored.get('design') and sha(fields) != restored['initializer_sha256']:
            raise ValueError(f'Changed candidate file: {fields}')
        return restored
    started = time.perf_counter()
    model, _, _, _ = engine.context(row, case / 'initialization', PROTOCOL, dataset_root=root)
    try:
        raw, seed = predict.sample(row, conditions(row, root))
        x = project(model, raw)
        design = save_design(case, model, x)
        raw_rho = np.asarray(model.H @ raw).ravel() / model.Hs
        rho = np.asarray(model.H @ x).ravel() / model.Hs
        npz(fields, raw_x=raw, x=x, density=rho)
        result = dict(design=design, seed=seed, initializer_sha256=sha(fields),
                      raw_vfe_pct=100 * abs(float(raw_rho.mean()) - model.target) / model.target,
                      connected_load_fraction=connectivity(model, rho))
    except NUMERICAL_ERRORS as exc:
        result = dict(error=str(exc))
    result['initialization_seconds'] = time.perf_counter() - started
    dump(record, result)
    return result


def summarize_result(solved, *, initialization_fe, initialization_eqfe, setup_seconds):
    history = solved.get('history', [])
    solve_fe = solved.get('total_FE', 0)
    eqfe = initialization_eqfe + solve_fe
    solve_seconds = solved.get('seconds', 0.)
    return dict(status=solved['status'], error=solved.get('error'), stop_step=solved.get('stop_step'),
                C0=history[0]['compliance'] if history else None, C500=solved.get('C500'),
                initialization_FE=initialization_fe, solve_FE=solve_fe, total_FE=initialization_fe + solve_fe,
                total_eqfe=eqfe, budget_converged=solved['status'] == 'converged' and eqfe <= 501,
                initialization_seconds=setup_seconds, solve_seconds=solve_seconds,
                total_seconds=setup_seconds + solve_seconds, source='local C04 FE/OC')


def evaluate_generated(predictor, row, root, case, cap):
    candidate = generate(predictor, row, root, case)
    if 'design' in candidate:
        solved = path(row, root, case, candidate['design'], cap)
    else:
        solved = dict(status='initialization_failed', error=candidate['error'])
    result = summarize_result(solved, initialization_fe=0, initialization_eqfe=0,
                              setup_seconds=candidate['initialization_seconds'])
    result.update({k: candidate.get(k) for k in ('raw_vfe_pct', 'connected_load_fraction')})
    return result


def evaluate_control(row, root, case, cap, method):
    started = time.perf_counter()
    model, physics, ledger, _ = engine.context(row, case / 'initialization', PROTOCOL, dataset_root=root)
    coarse = 0
    initialization_fe = 0
    try:
        if method == 'Uniform':
            field = model.initial()
        elif method == 'COARSE30':
            field, _ = fixed(model, physics, C30)
        else:
            reference = prepare(row, root, case)
            with np.load(case / 'references/fields.npz', allow_pickle=False) as fields:
                field = project(model, np.mean([fields[name] for name in fields.files], axis=0))
            initialization_fe = reference['total_FE']
            coarse = reference['FE_by_kind'].get('coarse_initialization', 0)
        design = save_design(case, model, field)
    except NUMERICAL_ERRORS as error:
        if method == 'EqualMean' and (case / 'references/FE_attempts.jsonl').is_file():
            events = engine.rows(case / 'references/FE_attempts.jsonl')
            initialization_fe = len(events)
            coarse = sum(e['kind'] == 'coarse_initialization' for e in events)
        design = None
        solved = dict(status='initialization_failed', error=str(error))
    if method == 'COARSE30':
        totals = ledger.summary()
        initialization_fe = totals['total_FE']
        coarse = totals['FE_by_kind'].get('coarse_initialization', 0)
    elapsed = time.perf_counter() - started
    del model
    if design is not None:
        solved = path(row, root, case, design, cap)
    return summarize_result(solved, initialization_fe=initialization_fe,
                            initialization_eqfe=initialization_fe - (1 - COARSE_WEIGHT) * coarse,
                            setup_seconds=elapsed)


def historical_c04(split, rows, archive):
    results = {}
    for row in rows:
        source = row['source_task_id']
        if split == 'id':
            filename = ID_RUN / source / 'feedback/result.json'
            item = read_json(filename) if filename.is_file() else None
        elif split == 'ood' and archive is not None:
            path_in_zip = f'cases/{source}/ab/c04/feedback/result.json'
            try:
                item = json.loads(archive.read(path_in_zip))
            except KeyError:
                item = None
        else:
            item = None
        if item and item.get('case') == row['task_key'] and item.get('cap') == CAP:
            results[row['task_key']] = dict(status=item['status'], error=item.get('error'),
                stop_step=item.get('stop_step'), C500=item.get('C_cap'), total_FE=item.get('total_FE'),
                total_eqfe=item.get('total_eqfe'), budget_converged=item.get('budget_converged'),
                source=f'C04 {split.upper()} archive')
    return results


def compare(output, records, expected, cap):
    uniform = {r['task_key']: r for r in records if r['method'] == 'Uniform'}
    grouped = defaultdict(list)
    for row in records:
        base = uniform[row['task_key']]
        row['T500'] = row['stop_step'] if row['status'] == 'converged' else cap
        base_steps = base['stop_step'] if base['status'] == 'converged' else cap
        row['delta_T500'] = row['T500'] - base_steps
        a, b = row.get('C500'), base.get('C500')
        row['compliance_gain_pct'] = 100 * (1 - a / b) if a and b else None
        grouped[row['method']].append(row)
    with (output / 'results.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    summary = {}
    for method, cases in grouped.items():
        gains = [r['compliance_gain_pct'] for r in cases if r['compliance_gain_pct'] is not None]
        totals = [r['total_eqfe'] for r in cases if r.get('total_eqfe') is not None]
        summary[method] = dict(covered=len(cases), expected=expected, complete=len(cases) == expected,
            mean_capped_OC=mean(r['T500'] for r in cases), delta_T500=mean(r['delta_T500'] for r in cases),
            converged=sum(r['status'] == 'converged' for r in cases),
            budget_converged=sum(bool(r.get('budget_converged')) for r in cases),
            gain_pct=mean(gains) if gains else None, paired_compliance=len(gains),
            mean_total_eqfe=mean(totals) if totals else None)
    dump(output / 'SUMMARY.json', dict(cap=cap, methods=summary,
         c04_coverage=len(grouped['C04']), c04_expected=expected))


def run_split(checkpoint, rows, split, output, device, *, cap, fixed_controls, solver, smoke=False):
    output.mkdir(parents=True, exist_ok=True)
    artifact = load_weights(checkpoint)
    config = artifact['config']
    del artifact
    method = 'Recon-NG-TO' if config['recon_weight'] else 'NG-TO'
    control_methods = ['Uniform', 'COARSE30', 'EqualMean'] if fixed_controls else ['Uniform']
    require_identity(output / 'evaluation_inputs.json',
                     dict(model_sha256=sha(checkpoint), code=source_fingerprint(), split=split,
                          tasks=fingerprint([physical_identity(r) for r in rows]),
                          cap=cap, controls=control_methods, solver=solver if split == 'cr' else 'C04',
                          smoke=smoke, torch=str(torch.__version__), device=str(device)))
    root = stage(rows, split, output / 'physical')
    predictor = Predictor(checkpoint, device, allow_smoke=smoke)
    engine.SIMP = SIMP
    if split == 'cr':
        from run_cr300 import configure_worker
        configure_worker(root, output, solver)
    archived, reference = {}, {}
    if cap == CAP and not smoke:
        portable_archive = RESEARCH / 'standalone/c04_archive.json'
        if portable_archive.is_file():
            packaged = read_json(portable_archive).get(split, {})
            archived, reference = packaged.get('results', {}), packaged.get('uniform', {})
        elif split == 'id':
            archived = historical_c04(split, rows, None)
            reference = read_json(ID / 'data/c04/uniform.json')
        elif split == 'ood' and OOD_RUN.is_file():
            with ZipFile(OOD_RUN) as archive:
                archived = historical_c04(split, rows, archive)
            reference = read_json(ID / 'data/ood300/baselines.json')['Uniform']
    records = []
    for i, row in enumerate(rows, 1):
        by_method = {}
        for name in [*control_methods, method]:
            case = output / 'cases' / row['source_task_id'] / name
            result_file = case / 'result.json'
            if result_file.is_file():
                result = read_json(result_file)
            else:
                if name == method:
                    result = evaluate_generated(predictor, row, root, case, cap)
                else:
                    result = evaluate_control(row, root, case, cap, name)
                dump(result_file, result)
            by_method[name] = result
        key = row['task_key']
        c04 = archived.get(key)
        ref = reference.get(key, reference.get(row['source_task_id']))
        uniform = by_method['Uniform']
        if (c04 and ref and uniform.get('C500') and ref.get('C_cap')
                and uniform['status'] == ref['status'] and uniform['stop_step'] == ref['stop_step']
                and math.isclose(uniform['C500'], ref['C_cap'], rel_tol=1e-5)):
            by_method['C04'] = c04
        for name, item in by_method.items():
            records.append(dict(split=split, task_key=key, group_id=row['group_id'], method=name, **item))
        if i == 1 or i % 10 == 0 or i == len(rows):
            print(f'{split}: {i}/{len(rows)} cases', flush=True)
    compare(output, records, len(rows), cap)
