"""Seeded local update of a primitive union: only leaking corners are recomputed.

Stationary counterpart of HJ_local_update's growing region, for primitives that
are interpolated (tilted walls) rather than exact fixed points of the grid
operator.

Placed primitives P_i (each capped by its own terminal) carry a small
placement error, so ``F_i(P_i) != P_i`` almost everywhere, with
F_i(W) = min(ell_i, S_h(W)). Instead of "repairing" that error, which spreads
the update over the whole grid, each node j uses the one-step residual of its
own winning primitive i* = argmin_i P_i,j as a fixed per-node offset:

    c_j     = P_i*,j - min(ell_i*,j, S_h(P_i*)_j)
    F~(W)_j = min(ell_j, min(ell_j, S_h(W)_j) + c_j)

``S_h`` is the ``StationaryOperator`` stencil (stationary/operator.py), ell the joint terminal. Then:

* where the whole stencil of j has the same winner, the union B = min_i P_i
  satisfies F~(B)_j = B_j exactly: nothing to update there;
* |c_j| is the one-step placement residual, whether or not the terminal is
  active at j; for exact single-face fixed points every c_j is 0 and F~ is
  F_ell;
* everywhere F~(B) <= B (S_h is monotone and B <= P_i*), so B is a
  supersolution of F~ without any full-grid check;
* F~ is monotone and order preserving, so the descent W <- min(W, F~(W))
  from B converges to the fixed point of F~ below B.

The update therefore starts at the winner-switching nodes (the leaking
corners) and spreads only where values actually change. c_j needs only the
winner's values on j's stencil and is computed when j is first visited.

The result reproduces the joint fixed point up to the placement error of the
individual primitives. A calibrated value margin eps can be subtracted
afterwards for conservatism; F~ commutes with constant shifts.
"""
from time import perf_counter

import numpy as np
from numba import njit

from .operator import proposal as _proposal


def switching_seed(winner):
    """Nodes whose stencil (x, y, v neighbors; periodic theta) sees a different winning primitive.

    winner: int array of shape (x, y, v, theta)."""
    seed = np.zeros(winner.shape, bool)
    for axis in range(3):
        lo = [slice(None)] * 4
        hi = [slice(None)] * 4
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        differ = winner[tuple(lo)] != winner[tuple(hi)]
        seed[tuple(lo)] |= differ
        seed[tuple(hi)] |= differ
    differ = winner != np.roll(winner, -1, axis=3)
    seed |= differ | np.roll(differ, 1, axis=3)
    return seed


@njit(cache=True)
def _offset(values, terms, winner, offsets, known, i, nx, ny, nv, nt, cx, cy, bt, bv):
    if not known[i]:
        k = winner[i]
        row = values[k]
        offsets[i] = row[i] - min(terms[k, i], _proposal(row, i, nx, ny, nv, nt, cx, cy, bt, bv))
        known[i] = True
    return offsets[i]


@njit(cache=True)
def _seeded(src, term, values, terms, winner, visited, queue, count, shape, cx, cy, bt, bv, tol, budget):
    nx, ny, nv, nt = shape
    sy, sx = nv * nt, ny * nv * nt
    offsets = np.empty(src.size, np.float64)
    known = np.zeros(src.size, np.bool_)
    marks = np.zeros(src.size, np.int64)
    nxt = np.empty(src.size, np.int64)
    changed = np.empty(src.size, np.int64)
    proposed = np.empty(src.size, np.float64)
    evaluations = 0
    commits = 0
    for sweep in range(budget):
        if count == 0:
            return sweep, evaluations, commits, True
        # Jacobi: read every queued proposal before committing any of them.
        nchanged = 0
        for j in range(count):
            i = queue[j]
            visited[i] = True
            evaluations += 1
            c = _offset(values, terms, winner, offsets, known, i, nx, ny, nv, nt, cx, cy, bt, bv)
            q = min(src[i], term[i], min(term[i], _proposal(src, i, nx, ny, nv, nt, cx, cy, bt, bv)) + c)
            if src[i] - q > tol:
                changed[nchanged] = i
                proposed[nchanged] = q
                nchanged += 1
        stamp = sweep + 1
        ncount = 0
        for j in range(nchanged):
            i = changed[j]
            src[i] = proposed[j]
            commits += 1
            t, v = i % nt, (i // nt) % nv
            y, x = (i // sy) % ny, i // sx
            # Re-queue i and every interior node whose stencil reads i.
            for k in range(9):
                if k == 0:
                    n = i
                elif k == 1:
                    if x - 1 < 1:
                        continue
                    n = i - sx
                elif k == 2:
                    if x + 1 > nx - 2:
                        continue
                    n = i + sx
                elif k == 3:
                    if y - 1 < 1:
                        continue
                    n = i - sy
                elif k == 4:
                    if y + 1 > ny - 2:
                        continue
                    n = i + sy
                elif k == 5:
                    n = i - 1 if t else i + nt - 1
                elif k == 6:
                    n = i + 1 if t + 1 < nt else i - nt + 1
                elif k == 7:
                    if not v:
                        continue
                    n = i - nt
                else:
                    if v + 1 >= nv:
                        continue
                    n = i + nt
                if marks[n] != stamp:
                    marks[n] = stamp
                    nxt[ncount] = n
                    ncount += 1
        queue[:ncount] = nxt[:ncount]
        count = ncount
    return budget, evaluations, commits, count == 0


def seeded_solve(op, values, terminals, tol=1e-11, budget=200000):
    """Seeded local update of the union of placed primitives.

    op: an operator with ``shape``, ``cx``, ``cy``, ``bt``, ``bv``, e.g. ``StationaryOperator``.
    values: (m, *op.shape) placed primitives. terminals: (m, *op.shape) the face terminals ell_i.
    Each primitive is capped by its own terminal; the joint terminal is their minimum and its outer XY values are
    the fixed boundary. Returns the field W and statistics; ``visited`` marks every node the update evaluated."""
    terminals = np.ascontiguousarray(terminals, dtype=np.float64)
    values = np.ascontiguousarray(np.minimum(values, terminals), dtype=np.float64)
    if values.ndim != 5 or values.shape[1:] != op.shape or terminals.shape != values.shape:
        raise ValueError('values and terminals must be (m, *op.shape)')
    terminal = terminals.min(axis=0)
    if tol < 0 or budget < 1:
        raise ValueError('need tol >= 0 and a positive budget')
    start = perf_counter()
    winner = np.argmin(values, axis=0).astype(np.int64)
    W = np.minimum(np.take_along_axis(values, winner[None], 0)[0], terminal)
    W[[0, -1]] = terminal[[0, -1]]
    W[:, [0, -1]] = terminal[:, [0, -1]]
    interior = np.zeros(op.shape, bool)
    interior[1:-1, 1:-1] = True
    seed = switching_seed(winner) & interior if len(values) > 1 else np.zeros(op.shape, bool)
    setup_seconds = perf_counter() - start
    queue = np.empty(W.size, np.int64)
    seeded = np.flatnonzero(seed)
    queue[:len(seeded)] = seeded
    visited = np.zeros(W.size, bool)
    start = perf_counter()
    sweeps, evaluations, commits, converged = _seeded(
        W.ravel(), np.ascontiguousarray(terminal, dtype=np.float64).ravel(),
        values.reshape(len(values), -1), terminals.reshape(len(values), -1), winner.ravel(),
        visited, queue, len(seeded), op.shape, op.cx, op.cy, op.bt, op.bv, float(tol), int(budget))
    update_seconds = perf_counter() - start
    visited = visited.reshape(op.shape)
    n = int(interior.sum())
    return W, dict(sweeps=int(sweeps), evaluations=int(evaluations), commits=int(commits),
                   converged=bool(converged), setup_seconds=setup_seconds, update_seconds=update_seconds,
                   seed_nodes=int(len(seeded)), visited_nodes=int(visited.sum()), interior_nodes=n,
                   visited_fraction=float(visited.sum() / n), evaluations_per_interior_node=float(evaluations / n),
                   visited=visited)
