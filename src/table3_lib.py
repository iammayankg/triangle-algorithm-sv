"""Table 3 on one machine, with LIBSVM on every cell and certified gaps.

Cells (same data, subsamples and gamma as regime_battery.py):
  lin  gisette                 linear hard margin
  khm  gisette, ijcnn1         RBF hard margin
  kl2  all five datasets       RBF L2 margin K + I/C, C = 1
Solvers:
  gbt     block k=16, exact scan every iteration (the analysed variant)
  smo     our full-cache SMO (lin and kl2)
  libsvm  scikit-learn SVC, C=1e6 surrogate, tol 1e-3; kl2 uses the
          precomputed K + I/C, whose construction is timed as t_kernel

Every returned dual solution is normalised to a pair of hull points and
its bounds UB, LB are recomputed from scratch (t_cert, not part of time),
so `cert_gap` = (UB - LB)/UB means the same for every solver.  max_alpha_C
is the largest dual variable over the box bound (libsvm only).

Each run is a fresh single-threaded subprocess, one at a time; finished
runs are kept, so a restart resumes.  A failed run is recorded and the
rest continue.

  OMP_NUM_THREADS=1 python3 src/table3_lib.py --data-dir data --seeds 5 \
      --out results/table3.json
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
EPS, CAP, C, C_SURR = 1e-3, 600.0, 1.0, 1e6
CELLS = ['lin-gisette', 'khm-gisette', 'khm-ijcnn1', 'kl2-gisette',
         'kl2-w8a', 'kl2-a9a', 'kl2-covtype', 'kl2-ijcnn1']
SOLVERS = {'lin': ['gbt', 'smo', 'libsvm'], 'khm': ['gbt', 'libsvm'],
           'kl2': ['gbt', 'smo', 'libsvm']}


def certify(X, y, coef, kind, gamma):
    """(UB, LB) of the hull points given by |coef|, normalised per class."""
    from sklearn.metrics.pairwise import rbf_kernel
    c = np.abs(coef)
    c = np.where(y > 0, c / c[y > 0].sum(), -c / c[y < 0].sum())
    sv = np.flatnonzero(c)
    if kind == 'lin':
        f = X @ (X[sv].T @ c[sv])
    else:
        f = np.concatenate([rbf_kernel(X[s:s + 1000], X[sv], gamma=gamma) @ c[sv]
                            for s in range(0, len(X), 1000)])
        if kind == 'kl2':
            f = f + c / C
    ub = float(np.sqrt(max(f @ c, 0.0)))
    return ub, float(f[y > 0].min() - f[y < 0].max()) / ub


def run_one(cell, solver, seed, data_dir):
    from full_battery import _load_cached
    from regime_battery import _subsample
    kind, name = cell.split('-', 1)
    X, y01, _, _ = _load_cached(name, data_dir, 100_000, seed)
    if kind != 'lin':
        X, y01 = _subsample(X, y01, 10_000, seed)
    gamma = None if kind == 'lin' else 1.0 / X.shape[1]
    V, W = X[y01 == 1], X[y01 == 0]
    X = np.vstack([V, W])
    y = np.concatenate([np.ones(len(V)), -np.ones(len(W))])
    out = dict(cell=cell, solver=solver, seed=seed, n=len(X), d=X.shape[1])
    if solver == 'gbt':
        from kernel_ta import KernelETA
        from triangle_algorithm import EnhancedTriangleAlgorithm
        kw = dict(step_mode='block', block_size=16, prioritized=False,
                  zigzag_strategy='pairwise', seed=0)
        if kind == 'lin':
            ta = EnhancedTriangleAlgorithm(V, W, **kw)
        else:
            ta = KernelETA(V, W, kernel='rbf', gamma=gamma,
                           **(dict(reg_C=C) if kind == 'kl2' else {}), **kw)
        r = ta.solve_distance(eps=EPS, max_iter=2_000_000, time_cap=CAP)
        coef = np.zeros(len(X))
        for i, w in r.weights_V.items():
            coef[i] = w
        for j, w in r.weights_W.items():
            coef[len(V) + j] = w
        out.update(time=r.time, iters=r.iterations, cols=ta.col_evals,
                   status=r.status)
    elif solver == 'smo':
        from kernel_ta import KernelSMO
        from smo import SMO
        kw = dict(tol=EPS, max_iter=2_000_000, time_cap=CAP, cache_rows=len(X))
        s = SMO(X, y, C=1e12, **kw) if kind == 'lin' else \
            KernelSMO(X, y, kernel='rbf', gamma=gamma, reg_C=C, **kw)
        r = s.solve()
        coef = r.alpha
        out.update(time=r.time, iters=r.iterations, cols=s.row_evals,
                   status=r.status)
    else:
        import warnings
        from sklearn.metrics.pairwise import rbf_kernel
        from sklearn.svm import SVC
        warnings.simplefilter('ignore')
        t_kernel, A = 0.0, X
        kw = dict(kernel='linear') if kind == 'lin' else \
            dict(kernel='rbf', gamma=gamma)
        if kind == 'kl2':
            t0 = time.perf_counter()
            A = rbf_kernel(X, gamma=gamma)
            A[np.diag_indices_from(A)] += 1.0 / C
            t_kernel = time.perf_counter() - t0
            kw = dict(kernel='precomputed')
        t0 = time.perf_counter()
        m = SVC(C=C_SURR, tol=EPS, max_iter=2_000_000, cache_size=1000,
                **kw).fit(A, y)
        t_fit = time.perf_counter() - t0
        coef = np.zeros(len(X))
        coef[m.support_] = m.dual_coef_.ravel()
        out.update(time=t_fit + t_kernel, t_fit=t_fit, t_kernel=t_kernel,
                   iters=int(np.max(m.n_iter_)),
                   max_alpha_C=float(np.abs(coef).max() / C_SURR),
                   status='converged' if m.fit_status_ == 0 else 'maxiter')
        del A
    t0 = time.perf_counter()
    ub, lb = certify(X, y, coef, kind, gamma)
    out.update(t_cert=time.perf_counter() - t0, dist=ub, lb=lb,
               cert_gap=(ub - lb) / ub, sv=int(np.count_nonzero(coef)),
               peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
               / 1024 ** 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--cells', nargs='*', default=CELLS)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--out', default='results/table3.json')
    ap.add_argument('--single', nargs=3, metavar=('CELL', 'SOLVER', 'SEED'))
    a = ap.parse_args()
    if a.single:
        cell, solver, seed = a.single
        print(json.dumps(run_one(cell, solver, int(seed), a.data_dir)))
        return
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(out.read_text()) if out.exists() else []
    done = {(r['cell'], r['solver'], r['seed']) for r in rows
            if r['status'] != 'error'}
    rows = [r for r in rows if r['status'] != 'error']
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1')
    for seed in range(a.seeds):
        for cell in a.cells:
            for solver in SOLVERS[cell.split('-', 1)[0]]:
                if (cell, solver, seed) in done:
                    continue
                p = subprocess.run(
                    [sys.executable, str(HERE / 'table3_lib.py'), '--single',
                     cell, solver, str(seed), '--data-dir', a.data_dir],
                    env=env, capture_output=True, text=True)
                if p.returncode:
                    r = dict(cell=cell, solver=solver, seed=seed,
                             status='error', error=p.stderr[-2000:])
                    print(f'{cell} {solver} seed {seed}: ERROR\n{p.stderr}',
                          flush=True)
                else:
                    r = json.loads(p.stdout.strip().splitlines()[-1])
                    print(f"{cell:12s} {solver:7s} seed {seed}: "
                          f"{r['time']:7.2f} s  dist {r['dist']:.5f}  "
                          f"gap {r['cert_gap']:.2e}  {r['status']}", flush=True)
                rows.append(r)
                out.write_text(json.dumps(rows, indent=1))
    from full_battery import ci95
    print('\n| cell | solver | time (s) | cert (s) | dist | max certified gap '
          '| converged |\n|--|--|--:|--:|--:|--:|--:|')
    for cell in a.cells:
        for solver in SOLVERS[cell.split('-', 1)[0]]:
            rs = [r for r in rows if (r['cell'], r['solver']) == (cell, solver)
                  and r['status'] != 'error']
            if not rs:
                continue
            t, h = ci95([r['time'] for r in rs])
            print(f"| {cell} | {solver} | {t:.2f} ± {h:.2f} | "
                  f"{np.mean([r['t_cert'] for r in rs]):.2f} | "
                  f"{np.mean([r['dist'] for r in rs]):.5f} | "
                  f"{max(r['cert_gap'] for r in rs):.2e} | "
                  f"{sum(r['status'] == 'converged' for r in rs)}/{len(rs)} |")


if __name__ == '__main__':
    main()
