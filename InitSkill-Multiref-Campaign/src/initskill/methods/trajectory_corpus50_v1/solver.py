"""top88-style density-filtered SIMP/OC, feasible-side multiplier bisection."""
import numpy as np
from initskill.physics import SIMP as BaseSIMP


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
