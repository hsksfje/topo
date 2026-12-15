"""Train one graph-based predictor and evaluate it with C04 SIMP/OC."""
import argparse
from functools import cached_property, lru_cache
import inspect
import math
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
from scipy import sparse
import torch

PROJECT = Path(__file__).resolve().parents[1]
if not (PROJECT / 'ng_to').is_dir():
    PROJECT, = (item for item in PROJECT.glob('NG-TO An Implicit*') if item.is_dir())
sys.path.insert(0, str(PROJECT))

from ng_to.data import ID, RESEARCH, conditions, datasets, dump, fingerprint, label, label_fingerprint
from ng_to.data import physical_identity, read_json, sha, source_fingerprint, stage
from ng_to.evaluate import OOD_RUN, compare, connectivity, evaluate_control, historical_c04, summarize_result
from ng_to.train import batches, load_weights, require_identity, save_weights
from initskill.methods.report07_complete_v1 import engine
from initskill.methods.report07_complete_v1.actions import project
from initskill.methods.report07_complete_v1.common import npz
from initskill.methods.report07_complete_v1.vendor_extra import stress
from initskill.methods.trajectory_corpus50_v1.solver import SIMP
from initskill.physics import mesh
from locking import LOCK_EX, LOCK_NB, flock
from numerics import CAP, NUMERICAL_ERRORS, PROTOCOL, measure, path
from run_fixed_controls import save_design


class Grid:
    def __init__(self, nx, ny):
        self.nx, self.ny = nx, ny
        nodes, self.cells, centers = mesh(nx, ny)
        self.nodes = (2 * nodes / [nx, ny] - 1).astype(np.float32)
        self.centers = (2 * centers / [nx, ny] - 1).astype(np.float32)
        self.incidence = self.cells.reshape(-1)
        self.degree = np.bincount(self.incidence, minlength=len(nodes))

    def to_nodes(self, values):
        values = np.asarray(values)
        if values.ndim == 2:
            return np.column_stack([self.to_nodes(values[:, column]) for column in range(values.shape[1])])
        return np.bincount(self.incidence, weights=np.repeat(values, 4),
                           minlength=len(self.nodes)) / self.degree

    def node_ids(self, points):
        indices = np.rint((points + 1) * .5 * [self.nx, self.ny]).astype(np.int64)
        return indices[:, 0] * (self.ny + 1) + (self.ny - indices[:, 1])

    @cached_property
    def adjacency(self):
        edges = np.stack((self.cells, np.roll(self.cells, -1, axis=1)), axis=-1).reshape(-1, 2)
        directed = np.concatenate((edges, edges[:, ::-1]))
        result = sparse.csr_matrix((np.ones(len(directed), dtype=np.int32), directed.T),
                                   shape=(len(self.nodes), len(self.nodes)))
        result.data[:] = 1
        return result

    @cached_property
    def two_hop(self):
        graph = self.adjacency + sparse.eye(len(self.nodes), format='csr', dtype=np.int32)
        expanded = (graph @ graph).tocsr()
        expanded.data[:] = 1
        return expanded


@lru_cache(maxsize=2)
def grid_for(nx, ny):
    return Grid(nx, ny)


def code_fingerprint(method):
    return fingerprint([source_fingerprint(), sha(inspect.getfile(method)), sha(__file__)])


def physical_fields(graph, model, folder):
    cache = folder / 'uniform_fields.npz'
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            return data['displacement'], data['cell_stress']
    model.cost_kind = 'initializer_uniform_FE'
    state = measure(model, model.initial())
    cfg = model.config
    modulus = cfg.emin + (cfg.emax - cfg.emin) * state['density'] ** cfg.penal
    displacement = state['u'].reshape(len(graph.nodes), 2)
    cell_stress = stress(model, state) * modulus[:, None]
    npz(cache, displacement=displacement, cell_stress=cell_stress)
    return displacement, cell_stress


def training_data(method, rows, out):
    root = stage(rows, 'train', out / 'physical')
    graph = grid_for(64, 64)
    samples = []
    labels = []
    engine.SIMP = SIMP
    for i, row in enumerate(rows, 1):
        p = conditions(row, root)
        fields = None
        if method.REQUIRES_FE:
            folder = out / 'training_fields' / row['source_task_id']
            model, _, _, _ = engine.context(row, folder, PROTOCOL, dataset_root=root)
            fields = physical_fields(graph, model, folder)
        samples.append(method.feature_arrays(graph, p, fields))
        labels.append(label(row))
        if i % 100 == 0 or i == len(rows):
            print(f'{method.METHOD} prepared {i}/{len(rows)} training cases', flush=True)
    return graph, samples, labels


def train(method, rows, output, config, device, *, smoke):
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(method=method.METHOD, config=config, source=code_fingerprint(method),
                    dataset=label_fingerprint(rows), cases=len(rows), smoke=smoke,
                    torch=str(torch.__version__), device=str(device))
    require_identity(output / 'training_inputs.json', identity)
    model_file = output / 'model.pt'
    frozen_file = output / 'FROZEN.json'
    if model_file.is_file() and frozen_file.is_file():
        if read_json(frozen_file)['model_sha256'] != sha(model_file):
            raise ValueError(f'Model hash mismatch: {model_file}')
        return model_file
    graph, samples, labels = training_data(method, rows, output)
    stats = method.training_stats(samples)
    torch.manual_seed(config['seed'])
    model = method.Network(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['rate'], betas=tuple(config['betas']))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config['decay_every'], gamma=config['gamma'])
    latest = output / 'training.resume.pt'
    history = []
    if latest.exists():
        saved = load_weights(latest)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        history = saved['history']
    for epoch in range(len(history) + 1, config['epochs'] + 1):
        model.train()
        epoch_loss = 0.
        started = time.perf_counter()
        for batch in batches(len(rows), config['batch'], seed=config['seed'] + epoch):
            optimizer.zero_grad(set_to_none=True)
            for index in batch.tolist():
                loss = method.loss(model, graph, samples[index], labels[index], stats, device)
                if not torch.isfinite(loss):
                    raise ValueError(f'Non-finite loss at {rows[index]["task_key"]}')
                (loss / len(batch)).backward()
                epoch_loss += float(loss.detach())
            optimizer.step()
        history.append(dict(epoch=epoch, loss=epoch_loss / len(rows), seconds=time.perf_counter() - started,
                            rate=optimizer.param_groups[0]['lr']))
        scheduler.step()
        save_weights(latest, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                  scheduler=scheduler.state_dict(), history=history))
        print(f'{method.METHOD} epoch {epoch}/{config["epochs"]} loss={history[-1]["loss"]:.6g}', flush=True)
    save_weights(model_file, dict(model=model.state_dict(), statistics=stats, training=identity))
    dump(output / 'training_history.json', history)
    dump(frozen_file, dict(model_sha256=sha(model_file), method=method.METHOD,
                           deployable=not smoke and len(rows) == 1000))
    return model_file


@torch.inference_mode()
def evaluate_design(method, network, stats, device, row, root, case, cap):
    folder = case / 'initializer'
    candidate = case / 'candidate.json'
    arrays_path = case / 'initializer.npz'
    if candidate.is_file():
        initialization = read_json(candidate)
        if 'design' in initialization and sha(arrays_path) != initialization['initializer_sha256']:
            raise ValueError(f'Changed initializer: {arrays_path}')
    else:
        started = time.perf_counter()
        ledger = None
        try:
            model, _, ledger, _ = engine.context(row, folder, PROTOCOL, dataset_root=root)
            graph = grid_for(row['nx'], row['ny'])
            fields = physical_fields(graph, model, folder) if method.REQUIRES_FE else None
            features = method.feature_arrays(graph, conditions(row, root), fields)
            raw = np.asarray(method.predict(network, graph, features, stats, device), dtype=np.float64)
            if raw.shape != (len(model.cells),) or not np.isfinite(raw).all():
                raise ValueError('Invalid predicted design')
            x = project(model, raw)
            design = save_design(case, model, x)
            rho = model.physical(x)
            npz(arrays_path, raw_x=raw, x=x, density=rho)
            initialization = dict(design=design, initializer_sha256=sha(arrays_path),
                                  raw_vfe_pct=100 * abs(float(model.physical(raw).mean()) - model.target) / model.target,
                                  connected_load_fraction=connectivity(model, rho))
        except NUMERICAL_ERRORS as error:
            initialization = dict(error=str(error))
        initialization.update(seconds=time.perf_counter() - started,
                              fe=ledger.summary()['total_FE'] if ledger is not None else 0)
        dump(candidate, initialization)
    if 'design' in initialization:
        solved = path(row, root, case, initialization['design'], cap)
    else:
        solved = dict(status='initialization_failed', error=initialization['error'])
    result = summarize_result(solved, initialization_fe=initialization['fe'],
                              initialization_eqfe=initialization['fe'], setup_seconds=initialization['seconds'])
    result.update({key: initialization.get(key) for key in ('raw_vfe_pct', 'connected_load_fraction')})
    return result


def evaluate(method, rows, split, output, checkpoint, args, device, *, smoke):
    output.mkdir(parents=True, exist_ok=True)
    cap = 10 if smoke else CAP
    frozen = read_json(checkpoint.with_name('FROZEN.json'))
    if (frozen['method'] != method.METHOD or frozen['model_sha256'] != sha(checkpoint)
            or not (smoke or frozen['deployable'])):
        raise ValueError('Expected an intact model for this method and the original FROZEN.json')
    saved = load_weights(checkpoint)
    network = method.Network(saved['training']['config']).to(device)
    network.load_state_dict(saved['model'])
    network.eval()
    controls = ['Uniform', 'COARSE30', 'EqualMean'] if args.fixed_controls else ['Uniform']
    require_identity(output / 'evaluation_inputs.json',
                     dict(method=method.METHOD, model=frozen['model_sha256'], source=code_fingerprint(method),
                          tasks=fingerprint([physical_identity(r) for r in rows]), split=split, cap=cap,
                          solver=args.cr_solver if split == 'cr' else 'C04', controls=controls, device=str(device)))
    root = stage(rows, split, output / 'physical')
    engine.SIMP = SIMP
    if split == 'cr':
        from run_cr300 import configure_worker
        configure_worker(root, output, args.cr_solver)
    archived, uniform = {}, {}
    if not smoke:
        portable_archive = RESEARCH / 'standalone/c04_archive.json'
        if portable_archive.is_file():
            packaged = read_json(portable_archive).get(split, {})
            archived, uniform = packaged.get('results', {}), packaged.get('uniform', {})
        elif split == 'id':
            archived = historical_c04(split, rows, None)
            uniform = read_json(ID / 'data/c04/uniform.json')
        elif split == 'ood' and OOD_RUN.is_file():
            with ZipFile(OOD_RUN) as archive:
                archived = historical_c04(split, rows, archive)
            uniform = read_json(ID / 'data/ood300/baselines.json')['Uniform']
    records = []
    for i, row in enumerate(rows, 1):
        results = {}
        for name in [*controls, method.METHOD]:
            case = output / 'cases' / row['source_task_id'] / name
            record = case / 'result.json'
            if record.is_file():
                result = read_json(record)
            else:
                try:
                    if name == method.METHOD:
                        result = evaluate_design(method, network, saved['statistics'], device, row, root, case, cap)
                    else:
                        result = evaluate_control(row, root, case, cap, name)
                except NUMERICAL_ERRORS as error:
                    result = dict(status='initialization_failed', error=str(error))
                dump(record, result)
            results[name] = result
        key = row['task_key']
        base = results['Uniform']
        prior = uniform.get(key, uniform.get(row['source_task_id']))
        if (key in archived and prior and base.get('C500') and prior.get('C_cap')
                and base['status'] == prior['status'] and base['stop_step'] == prior['stop_step']
                and math.isclose(base['C500'], prior['C_cap'], rel_tol=1e-5)):
            results['C04'] = archived[key]
        records.extend(dict(split=split, task_key=key, group_id=row['group_id'], method=name, **result)
                       for name, result in results.items())
        if i == 1 or i % 10 == 0 or i == len(rows):
            print(f'{method.METHOD} {split}: {i}/{len(rows)} cases', flush=True)
    compare(output, records, len(rows), cap)


def positive(value):
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return integer


def main(method):
    parser = argparse.ArgumentParser(description=f'{method.METHOD} on Train1000 and C04 FE/OC')
    choice = parser.add_subparsers(dest='action', required=True)
    verify = choice.add_parser('verify')
    verify.add_argument('--labels', action='store_true')
    train_args = choice.add_parser('train')
    train_args.add_argument('--epochs', type=positive, default=method.DEFAULTS['epochs'])
    train_args.add_argument('--batch', type=positive, default=method.DEFAULTS['batch'])
    train_args.add_argument('--seed', type=positive, default=method.DEFAULTS['seed'])
    eval_args = choice.add_parser('evaluate')
    eval_args.add_argument('--model', type=Path, required=True)
    smoke_args = choice.add_parser('smoke')
    for mode in (eval_args, smoke_args):
        mode.add_argument('--split', default='id' if mode is smoke_args else 'all',
                          choices=('id', 'ood', 'cr', 'all'))
        mode.add_argument('--cr-solver', default='cholmod', choices=('cholmod', 'superlu'))
        mode.add_argument('--fixed-controls', action='store_true')
    for mode in (train_args, eval_args, smoke_args):
        mode.add_argument('--out', type=Path, required=True)
        mode.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
        mode.add_argument('--threads', default=1, type=positive)
    args = parser.parse_args()
    splits = datasets()
    if args.action == 'verify':
        if args.labels:
            for row in splits['train']:
                label(row)
        print({name: len(rows) for name, rows in splits.items()}, flush=True)
        return
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'RUN.lock').open('a+') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        if args.action == 'train':
            config = dict(method.DEFAULTS, epochs=args.epochs, batch=args.batch, seed=args.seed)
            train(method, splits['train'], args.out, config, device, smoke=False)
            return
        smoke = args.action == 'smoke'
        model = train(method, splits['train'][:4], args.out / 'fit', method.SMOKE, device, smoke=True) if smoke else args.model
        for split in ('id', 'ood', 'cr') if args.split == 'all' else (args.split,):
            rows = splits[split][:1] if smoke else splits[split]
            evaluate(method, rows, split, args.out / split, model, args, device, smoke=smoke)
