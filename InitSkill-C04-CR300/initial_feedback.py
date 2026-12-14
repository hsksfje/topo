"""Step-zero FE diagnostics, using the same state format as the C04 OC solver."""
import time

import numpy as np

from numerics import (NUMERICAL_ERRORS, PROTOCOL, _record, context, digest, dump,
                      field_share, measure, npz, read, sha, summarize_fields)


def initial_probe(row, data, case, design):
    folder = case/'paths'/design
    report = folder/'initial_feedback.json'
    if report.is_file():
        return read(report)
    checkpoint = folder/'checkpoint.json'
    saved = read(checkpoint) if checkpoint.is_file() else None
    advanced = bool(saved and saved['history'][-1]['step'] > 0)
    # An imported (or previously solved) path may already be at step 30 or
    # later. Recover its spatial step-zero fields on a separate ledger.
    model, _, ledger, _ = context(row, folder/'probe0' if advanced else folder,
                                  PROTOCOL, dataset_root=data)
    started = time.perf_counter()
    try:
        if saved and not advanced:
            state = folder/saved['file']
            if sha(state) != saved['sha256']:
                raise ValueError('Step-zero checkpoint digest mismatch')
            with np.load(state,allow_pickle=False) as arrays:
                x = arrays['x'].copy()
                ev = {k:arrays[k].item() if arrays[k].ndim==0 else arrays[k].copy()
                      for k in arrays.files if k!='x'}
        else:
            with np.load(folder/'design.npz',allow_pickle=False) as arrays:
                x = arrays['x'].copy()
            if digest(x.tolist()) != design:
                raise ValueError('Design digest mismatch')
            model.cost_kind,model.cost_step = 'initial_FE',0
            ev = measure(model,x)
            if not advanced:
                entry = _record(0,ev)
                seconds = time.perf_counter()-started
                entry.update(seconds=seconds,fe=len(ledger.events))
                state = folder/'state_0000.npz'
                npz(state,x=x,**ev)
                dump(checkpoint,dict(file=state.name,sha256=sha(state),
                                     history=[entry],seconds=seconds))
        cfg = model.config
        modulus = cfg.emin+(cfg.emax-cfg.emin)*ev['density']**cfg.penal
        result = dict(status='valid',feedback=dict(
            step=0,C0=ev['compliance'],residual0=ev['residual'],volume0=ev['volume'],
            density0=summarize_fields(model,{'state':x})['state'],
            strain_energy_share0=field_share(model,modulus*ev['energy']),
            compliance_sensitivity_share0=field_share(model,np.maximum(-ev['gradient'],0))))
    except NUMERICAL_ERRORS as exc:
        result = dict(status='failed',error=str(exc))
    result['supplemental_FE'] = len(ledger.events) if advanced else 0
    dump(report,result)
    return result
