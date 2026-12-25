"""Stationary BRT operator and seeded local update (stationary/).

Run from the repository root: python -m pytest -q tests
"""
import numpy as np
import pytest

pytest.importorskip("numba")

from stationary import StationaryOperator, seeded_solve, switching_seed


def _l_shape(n=41, nt=16, dx=.1, alpha=20.):
    """Grid-aligned L: a horizontal and a vertical wall meeting near the origin (linear rectangle encoding)."""
    xs = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    theta = -np.pi + 2 * np.pi * np.arange(nt) / nt
    shape = (n, n, 1, nt)
    op = StationaryOperator(shape, dx, dx, theta, [1.])
    sa = np.sqrt(alpha)

    def wall(x, y):
        return np.broadcast_to((np.maximum(np.abs(x), sa * np.abs(y)) - .8)[:, :, None, None], shape).copy()

    return op, np.stack([wall(X - .6, Y + .1), wall(Y - .6, X + .1)])


def _exact(op, terminals):
    return np.stack([op.solve(e, tol=1e-13)[0] for e in terminals])


def test_operator_descends_to_a_fixed_point():
    op, terminals = _l_shape()
    J, stats = op.solve(terminals[0], tol=1e-13)
    assert stats["converged"] and np.all(J <= terminals[0])
    # One more full step changes nothing.
    again, more = op.solve(terminals[0], initial=J, tol=1e-13)
    assert more["sweeps"] == 1 and np.array_equal(again, J)


def test_exact_primitives_reproduce_the_joint_solve():
    op, terminals = _l_shape()
    J, _ = op.solve(terminals.min(axis=0), tol=1e-13)
    primitives = _exact(op, terminals)
    assert np.max(primitives.min(axis=0) - J) > 1e-2          # the union leaks at the corner
    W, stats = seeded_solve(op, primitives, terminals, tol=1e-13)
    assert stats["converged"] and 0 < stats["seed_nodes"] < stats["interior_nodes"]
    assert np.max(np.abs(W - J)) < 1e-9
    assert stats["visited_fraction"] < 1


def test_single_primitive_needs_no_update():
    op, terminals = _l_shape()
    P = _exact(op, terminals[:1])
    W, stats = seeded_solve(op, P, terminals[:1])
    assert stats["seed_nodes"] == 0 and stats["evaluations"] == 0
    np.testing.assert_array_equal(W[1:-1, 1:-1], P[0][1:-1, 1:-1])


@pytest.mark.parametrize("amplitude", [1e-3, 1e-2])
def test_smooth_placement_error_stays_bounded(amplitude):
    """A smooth placement error, including where the terminal is active, is absorbed by the offsets: the error
    of the result stays proportional to it (about 5x here, from accumulation along characteristics inside the
    updated region) and the update does not spread over the grid."""
    op, terminals = _l_shape()
    J, _ = op.solve(terminals.min(axis=0), tol=1e-13)
    P = _exact(op, terminals)
    n, nt = P.shape[1], P.shape[-1]
    xs = (np.arange(n) - n // 2) * .1
    X, Y, TH = np.meshgrid(xs, xs, -np.pi + 2 * np.pi * np.arange(nt) / nt, indexing="ij")
    noisy = P.copy()
    noisy[0] += amplitude * (np.sin(.7 * X + .3 * Y) * np.cos(TH))[:, :, None, :]
    _, clean = seeded_solve(op, P, terminals, tol=1e-13)
    W, perturbed = seeded_solve(op, noisy, terminals, tol=1e-13)
    assert np.max(np.abs(W - J)) <= 10 * amplitude
    assert perturbed["visited_nodes"] <= 1.2 * clean["visited_nodes"] < perturbed["interior_nodes"]


def test_switching_seed_marks_both_sides_and_wraps_theta():
    w = np.zeros((5, 5, 1, 4), np.int64)
    w[3:] = 1
    s = switching_seed(w)
    assert s[2:4].all() and not s[:2].any() and not s[4:].any()
    w = np.zeros((3, 3, 1, 4), np.int64)
    w[..., 0] = 1
    s = switching_seed(w)
    assert s[..., [0, 1, 3]].all() and not s[..., 2].any()
