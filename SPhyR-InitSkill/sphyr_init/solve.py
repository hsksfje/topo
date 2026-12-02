"""Native 64×64 CPU solver and portable trajectory output."""
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from .data import dump
from .locking import atomic_replace
from .method import initialize
from .numerics import SIMP, converged
from .physics import SolverConfig, mesh


class ProjectionError(ValueError):
    """The decoded reply could not yield a feasible initial field."""


def archive_state(folder, name, design, density):
    path = folder / f'{name}.npz'
    temp = folder / f'{name}.tmp.npz'
    np.savez_compressed(temp, x=design, density=density)
    atomic_replace(temp,path)


def optimize(folder, p, force, fixed, steps, raw=None):
    folder.mkdir(parents=True, exist_ok=True)
    nx, ny = p['elements_xy']
    with TemporaryDirectory(prefix='fea-', dir=folder) as temporary:
        tmp = Path(temporary)
        dump(tmp/'task.json', dict(schema='initskill-isotropic-task-v1', elements_xy=[nx,ny], volume_fraction=p['volume_fraction']))
        np.savez(tmp/'domain.npz', **dict(zip(('nodes','cells','centers'), mesh(nx,ny))))
        np.savez(tmp/'boundary_conditions.npz', force=force, fixed_dofs=fixed)
        model = SIMP(tmp, SolverConfig())
        if raw is None:
            design = model.initial()
        else:
            try:
                design = initialize(model, raw)
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                raise ProjectionError(str(error)) from error
        archive_state(folder, 'initial', design, np.clip(model.physical(design), model.config.xmin, 1))
        history = []
        failure = None
        started = time.monotonic()
        try:
            previous_x = previous_c = None
            for step in range(steps+1):
                candidate = design if step == 0 else model.update(design, ev)
                measured = model.evaluate(candidate)
                if not abs(measured['volume']-model.target) <= 1e-8:
                    raise ValueError('FE physical volume differs from target')
                r = dict(step=step, **{k:float(measured[k]) for k in ('compliance','volume','residual','grayness')})
                if previous_x is not None:
                    r.update(max_design_change=float(np.max(abs(candidate-previous_x))),
                             relative_compliance_change=abs(r['compliance']-previous_c)/max(abs(previous_c),1e-30))
                history.append(r)
                design, ev = candidate, measured
                previous_x, previous_c = design, r['compliance']
                if converged(history, model.target):
                    break
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            failure = str(error)
        success = converged(history, model.target)
        if history:
            archive_state(folder, 'final', design, ev['density'])
        dump(folder/'history.json', history)
        return dict(status='physics_failed' if failure else 'converged' if success else 'initialized' if steps == 0 else 'censored',
                    stop_step=history[-1]['step'] if history else None,
                    C0=history[0]['compliance'] if history else None,
                    Cfinal=history[-1]['compliance'] if history else None,
                    C500=history[min(500,len(history)-1)]['compliance'] if len(history)>500 or success else None,
                    physical_volume=history[0]['volume'] if history else None,
                    failure=failure, FE=model.fe_calls, seconds=time.monotonic()-started)
