"""Monotone first-order operator for stationary (converged) avoid BRTs.

Arrays have shape (x, y, v, theta), with a singleton v axis for the 3D Dubins
car. One step of the scheme at an interior node j is

    S(W)_j = W_j + |cx| (W_x - W_j) + |cy| (W_y - W_j)
                 + bt (max(W_theta-, W_theta+) - W_j) + bv (max(W_v-, W_v+) - W_j)

with the upwind x/y neighbors along the motion, the safety-maximizing turn
(and acceleration) and the CFL time step that keeps every weight
nonnegative. The terminal-capped step is F(W) = min(ell, S(W)). XY boundary
nodes are fixed; theta is periodic; at speed endpoints the missing neighbor
is the node itself (state-constrained control).

The descent from the terminal converges to the stationary fixed point J of F,
the converged BRT of the grid problem.
"""
from time import perf_counter

import numpy as np
from numba import njit


@njit(cache=True)
def proposal(src, i, nx, ny, nv, nt, cx, cy, bt, bv):
    """S(src) at flat index i (C order of (x, y, v, theta))."""
    t = i % nt
    v = (i // nt) % nv
    sy, sx = nv * nt, ny * nv * nt
    here = src[i]
    xm = i - sx if cx[v, t] < 0 else i + sx
    ym = i - sy if cy[v, t] < 0 else i + sy
    tm = i - 1 if t else i + nt - 1
    tp = i + 1 if t + 1 < nt else i - nt + 1
    vm = i - nt if v else i
    vp = i + nt if v + 1 < nv else i
    return (here + abs(cx[v, t]) * (src[xm] - here)
            + abs(cy[v, t]) * (src[ym] - here)
            + bt * (max(src[tm], src[tp]) - here)
            + bv * (max(src[vm], src[vp]) - here))


@njit(cache=True)
def _descend(src, term, shape, cx, cy, bt, bv, tol, budget):
    nx, ny, nv, nt = shape
    sy, sx = nv * nt, ny * nv * nt
    pending = np.zeros(src.size, np.bool_)
    for x in range(1, nx - 1):
        for y in range(1, ny - 1):
            base = (x * ny + y) * nv * nt
            pending[base:base + nv * nt] = True
    nxt = np.zeros(src.size, np.bool_)
    changed = np.empty(src.size, np.int64)
    values = np.empty(src.size, np.float64)
    evaluations = 0
    for sweep in range(budget):
        count = 0
        for i in range(src.size):
            if not pending[i]:
                continue
            evaluations += 1
            q = min(src[i], term[i], proposal(src, i, nx, ny, nv, nt, cx, cy, bt, bv))
            if src[i] - q > tol:
                changed[count] = i
                values[count] = q
                count += 1
        if not count:
            return sweep + 1, evaluations, True
        nxt[:] = False
        for j in range(count):
            i = changed[j]
            src[i] = values[j]
            t, v = i % nt, (i // nt) % nv
            y, x = (i // sy) % ny, i // sx
            nxt[i] = True
            if x > 1:
                nxt[i - sx] = True
            if x < nx - 2:
                nxt[i + sx] = True
            if y > 1:
                nxt[i - sy] = True
            if y < ny - 2:
                nxt[i + sy] = True
            nxt[i - 1 if t else i + nt - 1] = True
            nxt[i + 1 if t + 1 < nt else i - nt + 1] = True
            if v:
                nxt[i - nt] = True
            if v + 1 < nv:
                nxt[i + nt] = True
        pending, nxt = nxt, pending
    return budget, evaluations, False


class StationaryOperator:
    """Coefficients of the scheme on a grid.

    shape: (nx, ny, nv, nt). dx, dy: XY spacing. theta: nt uniform headings in [-pi, pi). speeds: nv uniform
    speeds. w_max, a_max: turn-rate and acceleration bounds. cfl: fraction of the monotone time-step bound."""

    def __init__(self, shape, dx, dy, theta, speeds, w_max=1., a_max=0., cfl=.8):
        nx, ny, nv, nt = self.shape = tuple(int(k) for k in shape)
        theta, speeds = np.asarray(theta, float), np.asarray(speeds, float)
        if min(nx, ny) < 3 or nt < 3 or nv < 1 or len(theta) != nt or len(speeds) != nv:
            raise ValueError('invalid grid')
        if not 0 < cfl <= 1 or min(dx, dy) <= 0 or min(w_max, a_max) < 0 or (nv == 1 and a_max):
            raise ValueError('invalid spacing, CFL or control bounds')
        dtheta = 2 * np.pi / nt
        if not np.allclose(np.diff(theta), dtheta):
            raise ValueError('theta must be uniformly spaced with no repeated endpoint')
        dv = speeds[1] - speeds[0] if nv > 1 else 1.
        if nv > 1 and (dv <= 0 or not np.allclose(np.diff(speeds), dv)):
            raise ValueError('speed must be increasing and uniformly spaced')
        vmax = float(np.max(np.abs(speeds)))
        self.dx, self.dy, self.cfl, self.w_max, self.a_max = dx, dy, cfl, w_max, a_max
        self.dt = cfl / (vmax / dx + vmax / dy + w_max / dtheta + a_max / dv)
        self.cx = self.dt * speeds[:, None] * np.cos(theta)[None, :] / dx
        self.cy = self.dt * speeds[:, None] * np.sin(theta)[None, :] / dy
        self.bt, self.bv = self.dt * w_max / dtheta, self.dt * a_max / dv
        if np.min(1 - abs(self.cx) - abs(self.cy) - self.bt - self.bv) < -1e-14:
            raise ValueError('non-monotone CFL')

    def solve(self, terminal, initial=None, tol=1e-12, budget=200000):
        """Descend from ``initial`` (default: the terminal) to the fixed point of F; XY boundary kept fixed."""
        term = np.ascontiguousarray(terminal, dtype=np.float64)
        W = np.array(term if initial is None else initial, dtype=np.float64, order='C', copy=True)
        if W.shape != self.shape or term.shape != self.shape:
            raise ValueError('field shape mismatch')
        start = perf_counter()
        sweeps, evaluations, converged = _descend(W.ravel(), term.ravel(), self.shape, self.cx, self.cy,
                                                  self.bt, self.bv, float(tol), int(budget))
        return W, dict(sweeps=int(sweeps), evaluations=int(evaluations), converged=bool(converged),
                       seconds=perf_counter() - start)
