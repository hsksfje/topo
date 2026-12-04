"""Portable adapter for the original multireference trajectory/checkpoint format."""
from collections import Counter
from threading import Lock
import time
import numpy as np

from initskill.methods.evidence_skill_pilot_v1.core import converged
from initskill.methods.report07_complete_v1.actions import fixed, project
from initskill.methods.report07_complete_v1.common import Protocol, dump, npz, read, sha
from initskill.methods.report07_complete_v1.data import transform_field
from initskill.methods.report07_complete_v1.engine import _record, context

CAP = 500
PREFIX = 30
PROTOCOL = Protocol()
C80 = 'COARSE80_MPC'
COARSE_WEIGHT = 0.13555687293003843

class RequestPacer:
    def __init__(self, interval=8.):
        self.interval = interval
        self.lock = Lock()
        self.next_start = 0.
        self.pause_until = 0.
        self.consecutive_limits = 0

    def reserve(self):
        while True:
            with self.lock:
                now = time.monotonic()
                wait_time = self.next_start-now
                if wait_time <= 0:
                    self.next_start = now+self.interval
                    return
            time.sleep(min(wait_time, 4))

    def cool_down(self):
        with self.lock:
            now=time.monotonic()
            self.next_start = max(self.next_start, now+65)
            self.consecutive_limits+=1
            if self.consecutive_limits >= 3:
                self.pause_until=now+120

    def is_paused(self):
        with self.lock:
            return time.monotonic()<self.pause_until

    def received(self):
        with self.lock:
            self.consecutive_limits=0


def action_for(method):
    return {'baseline': 'Uniform' if method == 'U' else method}


def prefix_result(history, events, error=None):
    prefix = history[:PREFIX + 1]
    valid = len(prefix) == PREFIX + 1
    measurements = {f'C{k}': prefix[k]['compliance'] if k < len(prefix) else None
                    for k in (0, 10, 20, PREFIX)}
    return dict(valid=valid, **measurements, error=error if not valid else None,
                stop_step=prefix[-1]['step'] if prefix else None, FE_by_kind=dict(events))


def prefix_cost(history, result):
    charges = Counter(result['FE_by_kind'])
    if history:
        charges['fine_OC'] = min(PREFIX, len(history) - 1)
    return charges


def path_work(case, method, out, limit, cached, *, initial_field=None, dataset_root=None,
              screen_steps=PREFIX):
    row = case['row']
    folder = out/'paths'/row['task_key']/method
    if cached is not None:
        source, result, history = cached
        if limit != CAP:
            return prefix_result(history, prefix_cost(history, result), result.get('error'))
        return result, history
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder/'CHECKPOINT.json'
    done = folder/'result.json'
    if limit == CAP and done.is_file():
        return read(done), read(folder/'history.json')
    prefix_file = folder / ('PREFIX.json' if screen_steps == PREFIX else f'PREFIX_{screen_steps}.json')
    if limit != CAP and prefix_file.is_file():
        return read(prefix_file)
    accepted = []
    elapsed = 0.
    started = time.monotonic()
    ledger = None
    error = None
    try:
        model, query, ledger, _ = context(row, folder, PROTOCOL, dataset_root=dataset_root)
        if saved.is_file():
            checkpoint = read(saved)
            accepted = checkpoint['history']
            elapsed = checkpoint['seconds']
            state = folder/checkpoint['file']
            if sha(state) != checkpoint['sha256']:
                raise ValueError('OC checkpoint digest mismatch')
            with np.load(state, allow_pickle=False) as fields:
                x = fields['x'].copy()
                current = {key[3:]: fields[key].copy() if fields[key].ndim else fields[key].item()
                           for key in fields.files if key.startswith('ev_')}
        else:
            x = initialize(model, query, action_for(method), out) if initial_field is None else initial_field
            model.cost_kind, model.cost_step = 'initial_FE', 0
            current = evaluate(model, x)
            accepted.append(_record(0, current))
            accepted[-1]['processing_seconds'] = elapsed + time.monotonic() - started
            npz(folder/'state_0000.npz', x=x, density=current['density'], step=0)

        def checkpoint_path():
            step = accepted[-1]['step']
            state = folder/f'checkpoint_{step}.npz'
            previous = read(saved)['file'] if saved.is_file() else None
            if previous == state.name:
                return
            npz(state, x=x, **{f'ev_{key}': value for key, value in current.items()})
            dump(saved, dict(file=state.name, sha256=sha(state), history=accepted,
                             seconds=elapsed+time.monotonic()-started))
            if previous and previous != state.name:
                (folder/previous).unlink(missing_ok=True)

        while accepted[-1]['step'] < limit and not converged(accepted, model.target):
            step = accepted[-1]['step'] + 1
            old_x, old_value = x, current
            model.cost_kind, model.cost_step = 'fine_OC', step
            x = model.update(old_x, old_value)
            current = evaluate(model, x)
            accepted.append(_record(step, current, x, old_x, old_value['compliance']))
            accepted[-1]['processing_seconds'] = elapsed + time.monotonic() - started
            if step % 30 == 0:
                checkpoint_path()
        checkpoint_path()
        true = converged(accepted, model.target)
        if limit == CAP:
            npz(folder/'state_final.npz', x=x, density=current['density'], step=accepted[-1]['step'])
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        error, true = str(exc), False
    counts = ledger.summary() if ledger is not None else dict(total_FE=0, FE_by_kind={})
    if limit != CAP:
        if screen_steps == PREFIX:
            result = prefix_result(accepted, counts['FE_by_kind'], error)
        else:
            true = bool(accepted and converged(accepted, model.target))
            result = dict(valid=bool(accepted) and (len(accepted) == limit + 1 or true),
                          stop_step=accepted[-1]['step'] if accepted else None,
                          error=error, FE_by_kind=counts['FE_by_kind'])
        dump(prefix_file, result)
        return result
    last = accepted[-1] if accepted else None
    result = dict(status='failed' if error else 'converged' if true else 'censored',
                  stop_step=last['step'] if last else None, Nconv=last['step'] if true else None,
                  Cfinal=last['compliance'] if true else None,
                  Ccap=last['compliance'] if last and error is None else None,
                  seconds=elapsed+time.monotonic()-started, error=error, **counts)
    dump(folder/'history.json', accepted)
    dump(done, result)
    return result, accepted


def coarse_compatible(q):
    """Check the same bilinear MPC support rank as CoarseMPC without FE."""
    feasible={}
    nx,ny=(n//2 for n in q['elements_xy'])
    for i,((u,v),axes) in enumerate(zip(q['support_xy'],q['support_axes'])):
        x,y=u*nx,v*ny
        ix,iy=min(int(x),nx-1),min(int(y),ny-1)
        a,b=x-ix,y-iy
        for axis,is_fixed in enumerate(axes):
            if not is_fixed:
                continue
            entry={}
            for dx,dy,w in ((0,0,(1-a)*(1-b)),(1,0,a*(1-b)),(0,1,(1-a)*b),(1,1,a*b)):
                if w>1e-15:
                    entry[ix+dx,iy+dy,axis]=w
            feasible[i,axis]=entry
    if not feasible:
        return False
    nodes=sorted({n for r in feasible.values() for n in r})
    if len(nodes)<len(feasible):
        return False
    matrix=np.asarray([[row.get(n,0.) for n in nodes] for row in feasible.values()])
    return bool(np.linalg.matrix_rank(matrix)==len(feasible))


def evaluate(model, x):
    result = model.evaluate(x)
    if (not np.isfinite(result['compliance']) or result['compliance'] <= 0
            or not 0 <= result['residual'] < 1e-6
            or not abs(result['volume'] - model.target) <= 1e-8):
        raise ValueError('Invalid receiver FE result or physical volume')
    return result


def load_snapshot(donor, root):
    path = Path(root) / donor['field']
    if sha(path) != donor['field_sha256']:
        raise ValueError('Selected donor density changed')
    with np.load(path, allow_pickle=False) as data:
        return data['x'].copy()


def initialize(model, query, action, root):
    if 'baseline' in action:
        model.cost_kind = 'baseline_initial'
        if action['baseline'] == 'Uniform':
            return model.initial()
        return fixed(model, query, action['baseline'])[0]
    x = load_snapshot(action['donor'], root)
    x = transform_field(x, model.nx, model.ny, action['transform'])
    return project(model, x)
