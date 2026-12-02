"""Native InitSkill SIMP/OC, volume calibration, and convergence rule."""
import math

import numpy as np
from scipy.special import expit, logit

from .physics import SIMP as BaseSIMP


def calibrate(model, field, alpha=1.):
    field = np.asarray(field, dtype=float)
    if field.shape != (len(model.cells),) or not np.isfinite(field).all():
        raise ValueError('Invalid decoded field')
    if not np.isfinite(alpha) or not 0 <= alpha <= 2:
        raise ValueError('alpha must be in [0,2]')
    lo, hi = -float(np.max(np.abs(alpha*field)))-50, float(np.max(np.abs(alpha*field)))+50
    xmin = model.config.xmin
    for _ in range(120):
        mid = (lo+hi)/2
        x = xmin+(1-xmin)*expit(alpha*field+mid)
        volume = model.physical(x).mean()
        if abs(volume-model.target) < 1e-11:
            return x
        if volume > model.target:
            hi = mid
        else:
            lo = mid
    raise ValueError('Physical volume cannot be calibrated')


class SIMP(BaseSIMP):
    def update(self, x, evaluation):
        c = self.config
        dc = np.minimum(evaluation['gradient'], 0.)
        low, high, feasible = 0., 1e9, None
        for _ in range(250):
            mid = .5*(low+high)
            new = np.clip(x*np.sqrt(-dc/self.dv/mid),
                          np.maximum(c.xmin, x-c.move), np.minimum(1., x+c.move))
            if self.physical(new).mean() > self.target:
                low = mid
            else:
                high, feasible = mid, new
            if (high-low)/(high+low) <= 1e-8 and feasible is not None:
                return feasible
        raise RuntimeError('OC multiplier bisection failed')


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def converged(history, target):
    """W updates, W+1 compliances; volume checked explicitly at every tail step."""
    if len(history) < 11 or history[-1]['step'] < 60:
        return False
    tail = history[-10:]
    if any(not finite(r.get(k)) for r in tail for k in
           ('max_design_change', 'relative_compliance_change', 'volume', 'residual')):
        return False
    cs = [r['compliance'] for r in history[-11:]]
    relative = [abs(history[s]['compliance']-history[s-1]['compliance'])/max(abs(history[s-1]['compliance']), 1e-30)
                for s in range(len(history)-10, len(history))]
    return (max(relative) <= 1e-4 and all(0 <= r['max_design_change'] <= .01
                and abs(r['volume']-target) <= 1e-8
                and 0 <= r['residual'] < 1e-6 for r in tail)
            and (max(cs)-min(cs))/max(abs(cs[-1]), 1e-30) <= 5e-4)


def project(model, x):
    values = np.asarray(x, dtype=float)
    return calibrate(model, logit(np.clip(values, model.config.xmin, 1-model.config.xmin)))
