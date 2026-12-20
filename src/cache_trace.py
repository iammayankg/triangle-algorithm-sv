"""Week-1 gate runs for the certificate-aware caching study.

Per (cell, solver, n, seed): solve once with a traced column cache, save
the access trace, then replay it offline under LRU, LFU, cert-dead,
cert-slack and Belady's OPT at cache budgets of 1%, 5%, 20% and 100% of
the columns an unbounded run computes.

The access sequence does not depend on the cache, so the solve may run
with a bounded online cache (--mem-gb) to stay inside RAM at large n; the
trace is complete either way.

Gate (24 Dec): if LRU is within ~10% of OPT at the 5% and 20% budgets,
certificate-driven eviction has little room (see the research plan).

Usage (data as for step_profile.py; ~minutes at n = 10k, longer at 100k):
  OMP_NUM_THREADS=1 python3 src/cache_trace.py --data-dir data \
      --cells covtype-kl2 a9a-kl2 ijcnn1-kl2 w8a-kl2 --n 10000 50000 100000 \
      --solvers guarded1 block16 --seeds 1 --out results/cache_gate.json
  python3 src/cache_trace.py --cells synthetic-kl2 synthsep-khm --n 2000  # smoke

Cells: <dataset>-kl2 (RBF, L2 soft margin K + I/C, C = 1, gamma = 1/d, as
in step_profile.py) or <dataset>-khm (RBF hard margin, sparser support,
so screening has more to remove).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from cache_replay import sweep          # noqa: E402
from column_cache import attach         # noqa: E402

EPS, CAP = 1e-3, 3600.0
SOLVERS = {'guarded1': ('block', 1), 'block16': ('block', 16),
           'auto': ('block', 'auto'), 'mdm': ('mdm', 1)}


def load(cell, n, seed, data_dir):
    name, kind = cell.rsplit('-', 1)
    if name == 'synthetic':
        from data import generate_overlap
        V, W = generate_overlap(20, n // 2, delta=2.5,
                                rng=np.random.default_rng(seed))
        return V, W, kind
    if name == 'synthsep':
        from data import generate_two_balls
        V, W = generate_two_balls(20, n // 2, 0.3,
                                  rng=np.random.default_rng(seed))
        return V, W, kind
    from full_battery import _load_cached
    from regime_battery import _subsample
    X, y, _, _ = _load_cached(name, data_dir, max(n, 100_000), seed)
    Xk, yk = _subsample(X, y, n, seed)
    return Xk[yk == 1], Xk[yk == 0], kind


def run(cell, solver, n, seed, data_dir, mem_gb, trace_dir, shrink_every,
        time_cap=CAP):
    from kernel_ta import KernelETA
    V, W, kind = load(cell, n, seed, data_dir)
    mode, k = SOLVERS[solver]
    reg = 1.0 if kind == 'kl2' else None
    ta = KernelETA(V, W, kernel='rbf', gamma=1.0 / V.shape[1], reg_C=reg,
                   step_mode=mode, block_size=k, zigzag_strategy='pairwise',
                   seed=0, shrink=True, shrink_every=shrink_every)
    col_bytes = 8 * (len(V) + len(W))
    budget = None
    if mem_gb:
        budget = max(64, int(mem_gb * 1024 ** 3 / col_bytes))
        if budget >= len(V) + len(W):
            budget = None
    store = attach(ta, budget=budget, policy='lru')
    t0 = time.perf_counter()
    r = ta.solve_distance(eps=EPS, max_iter=5_000_000, time_cap=time_cap)
    t_solve = time.perf_counter() - t0
    tag = f'{cell}_{solver}_n{n}_s{seed}'
    trace_dir.mkdir(parents=True, exist_ok=True)
    store.trace.save(trace_dir / f'{tag}.npz', cell=cell, solver=solver,
                     n=n, seed=seed)
    t0 = time.perf_counter()
    s = sweep(store.trace)
    t_replay = time.perf_counter() - t0
    return dict(cell=cell, solver=solver, n=n, seed=seed, status=r.status,
                iters=r.iterations, time=t_solve, replay_time=t_replay,
                gap=(r.distance - r.lower_bound) / r.distance,
                online_budget=budget, online_misses=ta.col_evals,
                col_mb=col_bytes / 1024 ** 2, **s)


def summarise(rows):
    for r in rows:
        print(f"\n{r['cell']} {r['solver']} n={r['n']} seed={r['seed']}: "
              f"{r['status']}, {r['iters']} it, {r['time']:.1f} s, "
              f"compulsory {r['compulsory']}, accesses {r['accesses']}, "
              f"screens {r['screens']}, cached columns later certified dead "
              f"{r['cached_then_dead']}, dead rows at first compute "
              f"{100 * r['dead_row_fraction']:.2f}%")
        print(f"  {'budget':>12s} {'lru':>9s} {'lfu':>9s} {'cert-dead':>9s} "
              f"{'cert-slack':>10s} {'opt':>9s} {'LRU/OPT-1':>9s}")
        for b in r['rows']:
            print(f"  {b['budget']:>6d} ({100 * b['fraction']:>3.0f}%) "
                  f"{b['lru']:>9d} {b['lfu']:>9d} {b['cert-dead']:>9d} "
                  f"{b['cert-slack']:>10d} {b['opt']:>9d} "
                  f"{100 * b['lru_over_opt']:>8.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--cells', nargs='*', default=['synthetic-kl2'])
    ap.add_argument('--solvers', nargs='*', default=['guarded1'])
    ap.add_argument('--n', nargs='*', type=int, default=[2000])
    ap.add_argument('--seeds', type=int, default=1)
    ap.add_argument('--mem-gb', type=float, default=32.0,
                    help='online cache cap while tracing (0 = unbounded)')
    ap.add_argument('--shrink-every', type=int, default=50)
    ap.add_argument('--time-cap', type=float, default=CAP,
                    help='solve time cap in seconds (status timeout after)')
    ap.add_argument('--trace-dir', default='results/cache_traces')
    ap.add_argument('--out', default='results/cache_gate.json')
    a = ap.parse_args()
    out = Path(a.out)
    rows = json.load(open(out)) if out.exists() else []
    done = {(r['cell'], r['solver'], r['n'], r['seed']) for r in rows}
    for cell in a.cells:
        for n in a.n:
            for solver in a.solvers:
                for seed in range(a.seeds):
                    if (cell, solver, n, seed) in done:
                        continue
                    r = run(cell, solver, n, seed, a.data_dir, a.mem_gb,
                            Path(a.trace_dir), a.shrink_every, a.time_cap)
                    rows.append(r)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    json.dump(rows, open(out, 'w'), indent=1)
                    summarise([r])
    print('\n=== all runs ===')
    summarise(rows)


if __name__ == '__main__':
    main()
