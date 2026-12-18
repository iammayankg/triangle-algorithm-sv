"""Checks for the bounded, traced column cache (src/column_cache.py) and
the offline replay (src/cache_replay.py).

1. An unbounded attached cache changes nothing: same iterations, distance,
   bounds and col_evals as the plain solver.
2. Any budget and policy leaves the solve itself unchanged (a recomputed
   column is identical, up to the last ulp after a compaction), and only
   col_evals grows.
3. The offline replay of the trace reproduces the online misses for every
   policy, so policies can be compared from one traced run.
4. Belady's OPT is a lower bound for every policy at every budget, and the
   unbounded misses equal the compulsory misses.
5. Screening is traced: slack snapshots and compaction drops appear, and a
   dropped column is never requested again.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from cache_replay import REPLAY_POLICIES, compulsory, replay, sweep  # noqa: E402
from column_cache import ACCESS, DROP, POLICIES, attach              # noqa: E402
from data import generate_overlap, generate_two_balls                                    # noqa: E402
from kernel_ta import KernelETA                                      # noqa: E402
from triangle_algorithm import EnhancedTriangleAlgorithm             # noqa: E402


def _data(n=250, d=8, seed=0, sep=False):
    rng = np.random.default_rng(seed)
    if sep:     # separated balls: screening certifies and compacts
        return generate_two_balls(d, n, 0.3, rng=rng)
    V, W = generate_overlap(d, n, delta=3.0, rng=rng)
    return V, W


def _make(kind, V, W, **kw):
    if kind == 'hard':
        return KernelETA(V, W, kernel='rbf', gamma=0.1, step_mode='block',
                         block_size=4, seed=0, shrink=True, shrink_every=10,
                         **kw)
    if kind == 'kernel':
        return KernelETA(V, W, kernel='rbf', gamma=0.5, reg_C=1.0,
                         step_mode='block', block_size=4, seed=0,
                         shrink=True, shrink_every=10, **kw)
    return EnhancedTriangleAlgorithm(V + 0.0, W + 0.0, step_mode='block',
                                     block_size=1, seed=0, **kw)


def _solve(ta):
    return ta.solve_distance(eps=1e-4, max_iter=20_000)


def _same(r0, r1):
    assert r0.status == r1.status
    assert r0.iterations == r1.iterations
    # bitwise equal until the first compaction; after it a recomputed
    # column (BLAS over the compacted rows) can differ from the sliced
    # cached one in the last ulp, as in the solver without this cache
    assert abs(r0.distance - r1.distance) <= 1e-12 * r0.distance
    assert abs(r0.lower_bound - r1.lower_bound) <= 1e-12 * r0.distance


def test_unbounded_is_transparent():
    V, W = _data()
    for kind in ('kernel',):
        ta0 = _make(kind, V, W)
        r0 = _solve(ta0)
        ta1 = _make(kind, V, W)
        store = attach(ta1, budget=None)
        r1 = _solve(ta1)
        _same(r0, r1)
        assert ta0.col_evals == ta1.col_evals
        assert compulsory(store.trace) == ta1.col_evals


def test_budgets_keep_the_solve_and_replay_matches():
    for kind, sep in (('kernel', False), ('hard', True)):
        _budgets(kind, sep)


def _budgets(kind, sep):
    V, W = _data(n=300, sep=sep)
    ta0 = _make(kind, V, W)
    r0 = _solve(ta0)
    unb = ta0.col_evals
    for policy in POLICIES:
        for budget in (4, max(4, unb // 5)):
            ta = _make(kind, V, W)
            store = attach(ta, budget=budget, policy=policy)
            r = _solve(ta)
            _same(r0, r)
            assert ta.col_evals >= unb
            assert store.peak <= budget
            assert replay(store.trace, budget, policy) == ta.col_evals, \
                (policy, budget)


def test_opt_is_a_lower_bound():
    V, W = _data(seed=1)
    ta = _make('kernel', V, W)
    store = attach(ta, budget=None)
    _solve(ta)
    t = store.trace
    comp = compulsory(t)
    for budget in (2, 5, comp // 4, comp // 2, comp):
        opt = replay(t, budget, 'opt')
        assert opt >= comp
        for p in REPLAY_POLICIES:
            assert replay(t, budget, p) >= opt, (p, budget)
    assert replay(t, None, 'lru') == comp
    s = sweep(t)
    assert s['compulsory'] == comp and len(s['rows']) == 4


def test_screening_is_traced():
    V, W = _data(n=400, seed=2, sep=True)
    ta = _make('hard', V, W)
    store = attach(ta, budget=None)
    _solve(ta)
    t = store.trace
    assert len(t.screens) > 0
    assert any(k == DROP for k, _ in t.events), 'no compaction happened'
    dropped = set()
    for kind, v in t.events:
        if kind == DROP:
            dropped.add(v)
        elif kind == ACCESS:
            assert v not in dropped, 'a compacted column was requested'


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print(f'{name}: ok')
