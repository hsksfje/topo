"""Q4 plane-stress SIMP/OC. Adapted from the local isotropic_simp.py equations.

Same x-major, top-row-first ordering and density filter as EngiBench/top88.
Independent implementation: no CFRC material, RBF, fiber variables or MMA.
All evaluations represent the design AFTER exactly `step` OC updates.
"""
from dataclasses import dataclass, asdict
import math
import time

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.linalg import splu


@dataclass(frozen=True)
class SolverConfig:
    rmin: float = 2.5
    penal: float = 3.0
    move: float = 0.2
    xmin: float = 1e-6
    emin: float = 1e-9
    emax: float = 1.0
    nu: float = 0.3
    residual_tolerance: float = 1e-6

    def __post_init__(self):
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError('Nonfinite solver parameter')
        if not (self.rmin > 0 and self.penal >= 1 and 0 < self.move <= 1
                and 0 <= self.xmin < 1 and 0 < self.emin < self.emax
                and -1 < self.nu < .5 and self.residual_tolerance > 0):
            raise ValueError('Invalid SIMP/OC settings')


def mesh(nx, ny):
    xx, yy = np.meshgrid(np.arange(nx+1), np.arange(ny, -1, -1))
    nodes = np.c_[xx.ravel(order='F'), yy.ravel(order='F')].astype(float)
    nr = np.arange(len(nodes)).reshape(ny+1, nx+1, order='F')
    cells = np.column_stack([a.ravel(order='F') for a in
                            (nr[1:, :-1], nr[1:, 1:], nr[:-1, 1:], nr[:-1, :-1])])
    return nodes, cells, nodes[cells].mean(axis=1)


def stiffness(nu):
    d = np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1-nu)/2]])/(1-nu**2)
    coords = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    ke = np.zeros((8, 8))
    for xi in (-1/np.sqrt(3), 1/np.sqrt(3)):
        for eta in (-1/np.sqrt(3), 1/np.sqrt(3)):
            dn = np.array([[-1+eta, 1-eta, 1+eta, -1-eta],
                           [-1+xi, -1-xi, 1+xi, 1-xi]])/4
            jac = dn @ coords
            deriv = np.linalg.solve(jac, dn)
            b = np.zeros((3, 8))
            b[0, 0::2], b[1, 1::2] = deriv[0], deriv[1]
            b[2, 0::2], b[2, 1::2] = deriv[1], deriv[0]
            ke += b.T @ d @ b * np.linalg.det(jac)
    return ke


class SIMP:
    def __init__(self, force, fixed, volume):
        self.config = SolverConfig()
        self.nx = self.ny = 64
        self.target = float(volume)
        if not self.config.xmin < self.target < 1:
            raise ValueError("Invalid volume")
        self.nodes, self.cells, self.centers = mesh(64, 64)
        self.fixed = np.flatnonzero(fixed)
        self.force = force.copy()
        filter_factory = None
        n = len(self.cells)
        if self.force.shape != (2*len(self.nodes),) or n != self.nx*self.ny:
            raise ValueError('Invalid geometry/force shapes')
        if not np.isfinite(self.force).all() or np.linalg.norm(self.force) == 0:
            raise ValueError('Nonfinite or zero force')
        if self.fixed.dtype.kind not in 'iu' or np.any(self.fixed < 0) or np.any(self.fixed >= len(self.force)):
            raise ValueError('Invalid constrained DOFs')
        if len(np.unique(self.fixed)) != len(self.fixed) or np.any(self.force[self.fixed] != 0):
            raise ValueError('Duplicate supports or force on constrained DOF')
        # The current kernel supports full, unit-square rectangular grids only.
        expected = mesh(self.nx, self.ny)
        if not all(np.array_equal(a, b) for a, b in zip((self.nodes, self.cells, self.centers), expected)):
            raise ValueError('Unsupported geometry: expected audited unit square grid')
        rigid = []
        for dof in self.fixed:
            x, y = self.nodes[dof//2]
            rigid.append([1., 0., -y] if dof % 2 == 0 else [0., 1., x])
        if np.linalg.matrix_rank(np.asarray(rigid)) < 3:
            raise ValueError('Supports leave a planar rigid-body mode')
        self.free = np.setdiff1d(np.arange(len(self.force)), self.fixed)
        self.edof = (2*self.cells[:, :, None]+np.arange(2)).reshape(-1, 8)
        self.rows = np.repeat(self.edof, 8, axis=1).ravel()
        self.cols = np.tile(self.edof, (1, 8)).ravel()
        self.ke = stiffness(self.config.nu)
        if filter_factory is None:
            tree = cKDTree(self.centers)
            pairs = tree.sparse_distance_matrix(tree, self.config.rmin, output_type='coo_matrix')
            self.H = sparse.coo_matrix((np.maximum(0., self.config.rmin-pairs.data),
                                       (pairs.row, pairs.col)), shape=(n, n)).tocsr()
            self.Hs = np.asarray(self.H.sum(axis=1)).ravel()
            self.dv = np.asarray(self.H.T @ (np.ones(n)/self.Hs)).ravel()
        else:
            self.H,self.Hs,self.dv=filter_factory(self.centers,self.config.rmin)
        self.fe_calls = 0

    def physical(self, x):
        return np.asarray(self.H @ x).ravel()/self.Hs

    def initial(self):
        return np.full(len(self.cells), self.target)

    def evaluate(self, x):
        x = np.asarray(x, dtype=float)
        c = self.config
        if x.shape != (len(self.cells),) or not np.isfinite(x).all() or np.any(x < c.xmin-1e-12) or np.any(x > 1+1e-12):
            raise ValueError('Invalid design density')
        rho = np.clip(self.physical(x), c.xmin, 1.)
        w = c.emin + (c.emax-c.emin)*rho**c.penal
        K = sparse.coo_matrix(((w[:, None, None]*self.ke).ravel(), (self.rows, self.cols)),
                              shape=(len(self.force), len(self.force))).tocsc()
        # Count every attempted factorization, including failed numerical solves.
        self.fe_calls += 1
        u = np.zeros_like(self.force)
        factor = splu(K[self.free][:, self.free])
        u[self.free] = factor.solve(self.force[self.free])
        ue = u[self.edof]
        energy = np.einsum('ei,ij,ej->e', ue, self.ke, ue)
        compliance = float(w @ energy)
        residual = float(np.linalg.norm((K@u-self.force)[self.free])/np.linalg.norm(self.force[self.free]))
        work=float(self.force[self.free]@u[self.free])
        balance=abs(compliance-work)/max(abs(work),1e-30)
        nonnegative=np.isfinite(energy).all() and energy.min()>=-1e-12*max(1.,float(np.max(np.abs(energy))))
        if not (np.isfinite(compliance) and compliance>0 and residual<c.residual_tolerance and
                np.isfinite(work) and work>0 and balance<=1e-6 and nonnegative):
            from precision_fem import refined_evaluation
            return refined_evaluation(self,x,rho,factor,u,residual)
        physical_gradient = -c.penal*(c.emax-c.emin)*rho**(c.penal-1)*energy
        gradient = np.asarray(self.H.T @ (physical_gradient/self.Hs)).ravel()
        return dict(compliance=compliance, volume=float(rho.mean()), grayness=float(np.mean(4*rho*(1-rho))),
                    residual=residual, density=rho, gradient=gradient, energy=energy, u=u)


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




def _record(step,ev,x=None,oldx=None,oldc=None):
    r=dict(step=step,**{k:float(ev[k]) for k in ('compliance','volume','residual','grayness')},seconds=time.time())
    if oldx is not None:r.update(max_design_change=float(np.max(abs(x-oldx))),relative_compliance_change=abs(ev['compliance']-oldc)/max(abs(oldc),1e-30))
    return r




def measure(model, x):
    ev = model.evaluate(x)
    if (not np.isfinite(ev['compliance']) or ev['compliance'] <= 0
            or not 0 <= ev['residual'] < 1e-6 or abs(ev['volume']-model.target) > 1e-8):
        raise ValueError('Invalid FE result or physical volume')
    return ev


