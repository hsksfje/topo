import os
import numpy as np
from scipy import sparse
from initskill.methods.benchmark_init_v1 import common as benchmark
from initskill.methods.benchmark_init_v1.filter_cache import cached_filter
from initskill.methods.report07_complete_v1 import engine
from initskill.physics import SIMP
FILTER_CACHE = None
CPU_SOLVER = "cholmod"


class CholeskyFactor:
    def __init__(self, factor):
        self.factor = factor

    def solve(self, rhs):
        from cvxopt import cholmod, matrix
        value = matrix(rhs)
        cholmod.solve(self.factor, value)
        return np.asarray(value).ravel()


class CrossResolutionSIMP(benchmark.BenchmarkSIMP):
    """Use one read-only CR CSR filter and the established robust benchmark FE."""
    def __init__(self, folder, config):
        SIMP.__init__(self, folder, config,
                      filter_factory=lambda centers, radius: cached_filter(FILTER_CACHE, centers, radius))

    def cpu_factor(self, system):
        if CPU_SOLVER == 'superlu':
            return super().cpu_factor(system)
        from cvxopt import cholmod, spmatrix

        pattern = sparse.tril(system, format='csc')
        indices = (pattern.indptr, pattern.indices)
        lower = pattern.tocoo(copy=False)
        matrix = spmatrix(lower.data, lower.row.astype(np.int64), lower.col.astype(np.int64),
                          size=lower.shape)
        previous = getattr(self, '_cholesky_pattern', None)
        try:
            if previous is None or any(not np.array_equal(a, b) for a, b in zip(indices, previous)):
                self._cholesky_symbolic = cholmod.symbolic(matrix, uplo='L')
                self._cholesky_pattern = tuple(a.copy() for a in indices)
            cholmod.numeric(matrix, self._cholesky_symbolic)
            return CholeskyFactor(self._cholesky_symbolic), 'cholmod-float64'
        except ArithmeticError:
            self._cholesky_pattern = None
            return super().cpu_factor(system)

    def update(self, x, ev):
        c = self.config
        dc = np.minimum(ev['gradient'], 0.)
        low, high, feasible = 0., 1e9, None
        lower, upper = np.maximum(c.xmin, x - c.move), np.minimum(1., x + c.move)
        for _ in range(250):
            mid = .5 * (low + high)
            new = np.clip(x * np.sqrt(-dc / self.dv / mid), lower, upper)
            # dv = H.T @ (1 / Hs); this is the mean of the filtered density.
            if float(self.dv @ new) / new.size > self.target:
                low = mid
            else:
                high, feasible = mid, new
            if (high - low) / (high + low) <= 1e-8 and feasible is not None:
                return feasible
        raise RuntimeError('Feasible-side OC bisection failed')


def configure_worker(data, out, solver="cholmod"):
    global FILTER_CACHE, CPU_SOLVER
    CPU_SOLVER = solver
    FILTER_CACHE = out / 'filter'
    benchmark.DATA = data
    os.environ['INITSKILL_FE_SOLVER'] = 'superlu'
    os.environ['INITSKILL_INCLUDE_CR'] = '1'
    os.environ['JAX_PLATFORMS'] = 'cpu'
    engine.SIMP = CrossResolutionSIMP


