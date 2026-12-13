"""Reuse the frozen META64 FE/OC kernel for reference layouts and resumable paths."""
from collections import Counter
from pathlib import Path
import time

import numpy as np

from fusion import C30, STRESS, cell_centers, physical_density, render, summarize_fields
from initskill.methods.evidence_skill_pilot_v1.core import converged
from initskill.methods.report07_complete_v1.actions import fixed
from initskill.methods.report07_complete_v1.common import Protocol, digest, dump, npz, read, sha
from initskill.methods.report07_complete_v1.engine import _record, context

CAP = 500
PREFIX = 30
PROTOCOL = Protocol()
COARSE_WEIGHT = 0.13555687293003843
NUMERICAL_ERRORS = (ValueError, RuntimeError, np.linalg.LinAlgError)


def prepare(row, data, case, extended=False):
    folder = case/'references'
    record = folder/'reference.json'
    if record.is_file():
        return read(record)
    model, p, ledger, _ = context(row, folder, PROTOCOL, dataset_root=data)
    fields, methods = {}, {}
    requested = ('PG1', C30, STRESS) + (('COARSE80_MPC',) if extended else ())
    for name in (*requested, 'PG2'):
        if name == 'PG2' and C30 in fields:
            break
        before = len(ledger.events)
        started = time.perf_counter()
        try:
            model.cost_kind = 'source_reference'
            fields[name] = fixed(model, p, name)[0]
            error = None
        except NUMERICAL_ERRORS as exc:
            error = str(exc)
        methods[name] = dict(error=error, seconds=time.perf_counter()-started,
                             events=dict(Counter(e['kind'] for e in ledger.events[before:])))
    if len(fields) < 2:
        raise ValueError('Fewer than two usable reference fields')
    payload = dict(grid=p['elements_xy'], volume_fraction=p['volume_fraction'],
                   loads=[dict(xy=xy, force=f) for xy,f in zip(p['load_xy'],p['forces'])],
                   supports=[dict(xy=xy, fixed_xy=a) for xy,a in zip(p['support_xy'],p['support_axes'])],
                   reference_fields=summarize_fields(model,fields))
    artifact = folder/'fields.npz'
    npz(artifact, **fields)
    result = dict(payload=payload, methods=methods, sha256=sha(artifact), **ledger.summary())
    dump(record, result)
    return result


def build_fields(row, data, case, recipes):
    """Render before scheduling OC so equal final designs can share one path."""
    folder = case/'references'
    ref = read(folder/'reference.json')
    artifact = folder/'fields.npz'
    if sha(artifact) != ref['sha256']:
        raise ValueError('Reference fields changed')
    with np.load(artifact, allow_pickle=False) as f:
        fields = {k:f[k] for k in f.files}
    model, _, _, _ = context(row, folder, PROTOCOL, dataset_root=data)
    values = []
    for recipe in recipes:
        try:
            x, metadata = render(model,fields,recipe)
            key = digest(x.tolist())
            path = case/'paths'/key/'design.npz'
            if not path.is_file():
                rho = physical_density(model,x)
                npz(path,x=x,density=rho)
            values.append(dict(design=key, **metadata))
        except (ValueError, TypeError) as exc:
            values.append(dict(error=str(exc)))
    return values


def measure(model, x):
    ev = model.evaluate(x)
    if (not np.isfinite(ev['compliance']) or ev['compliance'] <= 0
            or not 0 <= ev['residual'] < 1e-6 or abs(ev['volume']-model.target) > 1e-8):
        raise ValueError('Invalid FE result or physical volume')
    return ev


def field_share(model, values):
    ij = np.minimum((cell_centers(model)*8).astype(int),7)
    output = np.zeros((8,8))
    np.add.at(output,(ij[:,1],ij[:,0]),values)
    return (output/max(float(output.sum()),1e-30)).round(6).tolist()


def feedback(model, x, ev, history):
    cfg = model.config
    modulus = cfg.emin + (cfg.emax-cfg.emin)*ev['density']**cfg.penal
    return dict(C0=history[0]['compliance'], C5=history[5]['compliance'],
                C10=history[10]['compliance'], C20=history[20]['compliance'],
                C30=history[30]['compliance'], residual30=history[-1]['residual'],
                volume30=history[-1]['volume'], max_density_change30=history[-1]['max_design_change'],
                density30=summarize_fields(model,{'state':x})['state'],
                strain_energy_share30=field_share(model,modulus*ev['energy']),
                compliance_sensitivity_share30=field_share(model,np.maximum(-ev['gradient'],0)))


def path(row, data, case, design, steps):
    folder = case/'paths'/design
    prefix = folder/'prefix.json'
    final = folder/f'final_{steps}.json'
    report = prefix if steps==PREFIX else final
    if report.is_file():
        return read(report)
    model, _, ledger, _ = context(row,folder,PROTOCOL,dataset_root=data)
    state = folder/'checkpoint.json'
    history = []
    previous_seconds = 0.
    started = time.perf_counter()
    error = None

    def checkpoint():
        step = history[-1]['step']
        target = folder/f'state_{step:04d}.npz'
        old = read(state)['file'] if state.is_file() else None
        npz(target,x=x,**ev)
        dump(state,dict(file=target.name, sha256=sha(target),history=history,
                        seconds=previous_seconds+time.perf_counter()-started))
        if old and old != target.name and old != 'state_0030.npz':
            (folder/old).unlink(missing_ok=True)

    try:
        if state.is_file():
            resume = read(state)
            checkpoint_file = folder/resume['file']
            if sha(checkpoint_file) != resume['sha256']:
                raise ValueError('Checkpoint digest mismatch')
            with np.load(checkpoint_file,allow_pickle=False) as arrays:
                x = arrays['x'].copy()
                ev = {k:arrays[k].item() if arrays[k].ndim==0 else arrays[k].copy()
                      for k in arrays.files if k!='x'}
            history, previous_seconds = resume['history'], resume['seconds']
        else:
            with np.load(folder/'design.npz',allow_pickle=False) as datafile:
                x = datafile['x'].copy()
            if digest(x.tolist()) != design:
                raise ValueError('Design digest mismatch')
            model.cost_kind,model.cost_step = 'initial_FE',0
            ev = measure(model,x)
            entry = _record(0,ev)
            entry.update(seconds=previous_seconds+time.perf_counter()-started,fe=len(ledger.events))
            history.append(entry)
        while history[-1]['step'] < steps and not converged(history,model.target):
            step = history[-1]['step']+1
            old_x, old_C = x, ev['compliance']
            x = model.update(x,ev)
            model.cost_kind,model.cost_step = 'fine_OC',step
            ev = measure(model,x)
            entry = _record(step,ev,x,old_x,old_C)
            entry.update(seconds=previous_seconds+time.perf_counter()-started,fe=len(ledger.events))
            history.append(entry)
            if step == PREFIX and not prefix.is_file():
                checkpoint()
                dump(prefix,dict(status='valid',C30=entry['compliance'],stop_step=PREFIX,
                                 seconds=previous_seconds+time.perf_counter()-started,
                                 feedback=feedback(model,x,ev,history),**ledger.summary()))
            elif step % 50 == 0:
                checkpoint()
        if history and (not state.is_file() or read(state)['history'][-1]['step'] != history[-1]['step']):
            checkpoint()
    except NUMERICAL_ERRORS as exc:
        error = str(exc)
    if steps == 0:
        if not error and history and history[-1]['step'] == 0:
            modulus = model.config.emin + (model.config.emax-model.config.emin)*ev['density']**model.config.penal
            result = dict(status='valid', C0=history[0]['compliance'], stop_step=0,
                          feedback=dict(C0=history[0]['compliance'],
                                        density0=summarize_fields(model, {'state':x})['state'],
                                        strain_energy_share0=field_share(model, modulus*ev['energy']),
                                        compliance_sensitivity_share0=field_share(model,np.maximum(-ev['gradient'],0))))
        else:
            result = dict(status='failed', error=error or 'Initial checkpoint unavailable')
    elif steps == PREFIX:
        if prefix.is_file():
            return read(prefix)
        # A crash between checkpoint and prefix commit can be resumed without
        # repeating a paid FE evaluation.
        if not error and history and history[-1]['step'] == PREFIX:
            result = dict(status='valid', C30=history[-1]['compliance'], stop_step=PREFIX,
                          feedback=feedback(model,x,ev,history))
        else:
            result = dict(status='failed', error=error or 'Missing complete 30-step prefix')
    else:
        true = bool(history and not error and converged(history,model.target))
        result = dict(status='failed' if error else 'converged' if true else 'censored',
                      stop_step=history[-1]['step'] if history else None,
                      C500=history[-1]['compliance'] if history and not error else None,
                      error=error, history=history)
    result.update(seconds=previous_seconds+time.perf_counter()-started,**ledger.summary())
    dump(report,result)
    return result
