"""Isolated rerun with a timing breakdown (review items 3 and 4): plain
MDM, guarded k=1, block k=16 and BPCG on the two cells of Table 5

  gisette-l2   linear L2 soft margin, C=1 (full data, d=5000)
  ijcnn1-kl2   RBF L2 margin K+I/C, C=1, class-balanced 10k subsample

Every (cell, solver, seed) runs in its own fresh subprocess, one at a
time, so nothing else of this script is on the machine while a run is
timed; check `pgrep -af "src/.*\\.py"` is otherwise empty first.  Per
run it records wall-clock, iterations, columns, drops, distance, gap,
accuracy, peak RSS (ru_maxrss) and, for the ETA solvers, a breakdown of
the solve time into

  scan   time inside _select (the O(n+m) score scan and pair choice)
  column time inside _gram_col_V/_gram_col_W on cache misses
         (Gram or kernel column computation)
  step   time inside _step minus the column time it triggered: block
         assembly (the k' x n copies), the O(k'^2) guard, the line
         search and the cache update
  other  the remainder (bounds, certificate, bookkeeping)

Usage (sequential, ~10 min):
  OMP_NUM_THREADS=1 python3 src/step_profile.py --data-dir data --seeds 3 \
      --out results/step_profile.json

Corrective-FW baselines (2026-10-13 review; for the CFW rows `step` is
the linear algebra of the corrections and `scan` is not split out):
  OMP_NUM_THREADS=1 python3 -u src/step_profile.py --data-dir data --seeds 3 \
      --solvers bpcg-side cfw-qcmnp fcfw --out results/step_profile_cfw.json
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

EPS, CAP, C = 1e-3, 600.0, 1.0
CELLS = ['gisette-l2', 'ijcnn1-kl2', 'w8a-kl2', 'a9a-kl2', 'covtype-kl2']
SOLVERS = ['mdm', 'guarded1', 'block16', 'auto', 'bpcg']
ORDER = SOLVERS + ['bpcg-side', 'cfw-qcmnp', 'fcfw']
# added after the 2026-09-10 review: plain MDM and away-step FW with the exact
# receiver search every iteration (prioritized=False), the one-sided
# analogue of what Theorem 6 counts
EXTRA = ['mdm-exact', 'afw-exact', 'guarded1-exact', 'block16-exact',
         'manno16-exact']   # block16 without guard/fallback (Manno et al. 2018)
# added after the 2026-10-13 review: corrective FW (Halbey et al. 2025,
# src/corrective_fw.py) on the side parametrisation -- local pairwise
# steps only (= BPCG on side supports), the QC-MNP hybrid (a quadratic
# correction whenever a new atom has entered), and fully-corrective FW
CORRECTIVE = ['bpcg-side', 'cfw-qcmnp', 'fcfw']
# added after the third paperreview.ai review (Dec 2026): lazified BPCG
# (Tsuji et al. 2022, Alg. 2), the Enhanced Triangle Algorithm of Gupta and
# Kalantari (single toward steps with caching and prioritized search), and
# blockK-exact for any K (k sweep)
REVIEW3 = ['lbpcg', 'eta']
# per-run options (--opts JSON): eps, cap, cache_max (column budget),
# n_sub (kernel subsample size), marks (relative gaps to record work at)
OPTS = {}


def _marks_from_trace(trace, cols, marks):
    """First (iteration, seconds, col_evals, full-scan index) at which the
    certified relative gap (UB - LB)/UB falls to each mark."""
    hits, ms = {}, sorted(marks, reverse=True)
    for n, (it, t, ub, lb) in enumerate(trace):
        rel = (ub - lb) / ub if ub > 0 else 0.0
        while ms and rel <= ms[0]:
            hits[ms.pop(0)] = (it, t, cols[n] if cols else None, n + 1)
    return {f'{k:g}': v for k, v in hits.items()}


class Timers:
    """Wrap an ETA instance's scan, column and step methods with timers."""

    def __init__(self, ta):
        self.ta = ta
        self.scan = self.column = self.step = 0.0
        self.n_full_scans = self.n_select = self.n_side_updates = 0
        self._depth = 0
        self._count_full_scans()
        self._count_side_updates()
        self._wrap('_select', 'scan')
        self._wrap_col('_gram_col_V')
        self._wrap_col('_gram_col_W')
        self._wrap('_step', 'step')

    def _count_full_scans(self):
        # _select reports whether it did a full O(n+m) scan (5th return value)
        f = self.ta._select

        def g(*a, **kw):
            r = f(*a, **kw)
            self.n_select += 1
            self.n_full_scans += bool(r[4])
            return r
        self.ta._select = g

    def _count_side_updates(self):
        # one side update = one block transfer, pairwise transfer or
        # toward/away step on V or on W
        for name in ('_block_transfer_V', '_block_transfer_W', '_pairwise_p',
                     '_pairwise_q', '_apply_p', '_apply_q'):
            f = getattr(self.ta, name, None)
            if f is None:
                continue

            def g(*a, f=f, **kw):
                # count outermost calls only (a block transfer or pairwise
                # transfer may call _apply_p/_apply_q internally)
                self._depth += 1
                try:
                    r = f(*a, **kw)
                finally:
                    self._depth -= 1
                if self._depth == 0 and (r is None or r):
                    self.n_side_updates += 1
                return r
            setattr(self.ta, name, g)

    def counters(self):
        cache = 0
        for d in (getattr(self.ta, '_colV', {}), getattr(self.ta, '_colW', {})):
            for col in d.values():
                cache += sum(getattr(x, 'nbytes', 0) for x in col)
        return dict(n_full_scans=self.n_full_scans, n_select=self.n_select,
                    n_side_updates=self.n_side_updates,
                    cache_gb=cache / 1024 ** 3)

    def _wrap(self, name, key):
        f = getattr(self.ta, name)

        def g(*a, **kw):
            t = time.perf_counter()
            try:
                return f(*a, **kw)
            finally:
                setattr(self, key, getattr(self, key) + time.perf_counter() - t)
        setattr(self.ta, name, g)

    def _wrap_col(self, name):
        f = getattr(self.ta, name)

        def g(*a, **kw):
            before = self.ta.col_evals
            t = time.perf_counter()
            try:
                return f(*a, **kw)
            finally:
                if self.ta.col_evals != before:
                    self.column += time.perf_counter() - t
        setattr(self.ta, name, g)

    def breakdown(self, total):
        # column time triggered inside _step is nested in the step timer
        step = max(self.step - self.column, 0.0)
        return dict(t_scan=self.scan, t_column=self.column, t_step=step,
                    t_other=max(total - self.scan - self.column - step, 0.0))


def run_one(cell, solver, seed, data_dir):
    from bpcg import BPCG
    from full_battery import _load_cached, acc, sep_from_soft
    from regime_battery import _subsample
    from soft_margin import SoftMarginTA
    from kernel_ta import KernelETA

    eps = OPTS.get('eps', EPS)
    cap = OPTS.get('cap', CAP)
    marks = OPTS.get('marks') or []
    cache_max = OPTS.get('cache_max')
    n_sub = int(OPTS.get('n_sub', 10_000))
    name, kind = cell.rsplit('-', 1)
    X, y, Xt, yt = _load_cached(name, data_dir, 100_000, seed)
    if kind == 'l2':
        V, W = X[y == 1], X[y == 0]
        kw = dict(C=C)
        Cls, kern = SoftMarginTA, None
    else:
        Xk, yk = _subsample(X, y, n_sub, seed)
        V, W = Xk[yk == 1], Xk[yk == 0]
        gamma = 1.0 / X.shape[1]
        kw = dict(kernel='rbf', gamma=gamma, reg_C=C)
        Cls, kern = KernelETA, gamma
    out = dict(cell=cell, solver=solver, seed=seed, n=len(V) + len(W))
    out.update({k: v for k, v in OPTS.items() if k != 'marks'})
    if solver in CORRECTIVE:
        from corrective_fw import CorrectiveFW
        rule = {'bpcg-side': 'lps', 'cfw-qcmnp': 'qcmnp', 'fcfw': 'fcfw'}[solver]
        s = CorrectiveFW(V, W, kernel='linear' if kind == 'l2' else 'rbf',
                         gamma=kern, reg_C=C, corrective=rule, qc_every=1)
        t_col = [0.0]
        for name in ('colV', 'colW'):
            f = getattr(s, name)

            def g(i, f=f):
                before = s.col_evals
                t = time.perf_counter()
                try:
                    return f(i)
                finally:
                    if s.col_evals != before:
                        t_col[0] += time.perf_counter() - t
            setattr(s, name, g)
        r = s.solve_distance(eps=EPS, max_iter=2_000_000, time_cap=CAP)
        pred = (s.decision_function(Xt) > 0).astype(int)
        out.update(time=r.time, iters=r.iterations, oracle=s.col_evals,
                   dist=r.distance, status=r.status, n_drops=r.n_drops,
                   gap=(r.distance - r.lower_bound) / r.distance,
                   acc=float(np.mean(pred == yt)),
                   n_fw=r.n_fw, n_lps=r.n_lps, n_qc=r.n_qc,
                   n_qc_full=r.n_qc_full, n_qc_trunc=r.n_qc_trunc,
                   n_qc_fallback=r.n_qc_fallback, max_support=r.max_support,
                   t_column=t_col[0], t_linalg=r.t_linalg, t_step=r.t_linalg,
                   t_other=max(r.time - t_col[0] - r.t_linalg, 0.0))
    elif solver in ('bpcg', 'lbpcg'):
        s = BPCG(V, W, kernel='linear' if kind == 'l2' else 'rbf',
                 gamma=kern, reg_C=C, lazy=(solver == 'lbpcg'), marks=marks)
        r = s.solve_distance(eps=eps, max_iter=50_000_000, time_cap=cap)
        pred = (s.decision_function(Xt) > 0).astype(int)
        out.update(time=r.time, iters=r.iterations, oracle=s.col_evals,
                   dist=r.distance, status=r.status, n_drops=r.n_drops,
                   gap=(r.distance - r.lower_bound) / r.distance,
                   acc=float(np.mean(pred == yt)), n_lmo=r.n_lmo,
                   n_full_scans=r.n_lmo, n_fw=r.n_fw, n_pw=r.n_pw,
                   marks={f'{k:g}': v for k, v in s.mark_hits.items()})
    else:
        table = {'mdm': ('mdm', 1), 'guarded1': ('block', 1), 'eta': ('toward', 1),
                   'block16': ('block', 16), 'auto': ('block', 'auto'),
                   'mdm-exact': ('mdm', 1), 'afw-exact': ('away', 1),
                   'guarded1-exact': ('block', 1),
                   'block16-exact': ('block', 16),
                   'manno16-exact': ('block', 16)}
        if solver not in table and solver.startswith('block') \
                and solver.endswith('-exact'):
            table[solver] = ('block', int(solver[5:-6]))
        mode, k = table[solver]
        extra = dict(prioritized=False) if solver.endswith('-exact') else {}
        if solver.startswith('manno'):
            extra['guard'] = False
        if solver == 'eta':
            # the Enhanced Triangle Algorithm as published: toward steps
            # with the midpoint anti-zig-zag remedy and prioritized search
            extra['zigzag_strategy'] = 'midpoint'
        if cache_max is not None:
            extra['cache_max'] = int(cache_max)
        extra.setdefault('zigzag_strategy', 'pairwise')
        ta = Cls(V, W, step_mode=mode, block_size=k, seed=0, **kw, **extra)
        ta.trace, ta.trace_cols = [], []
        tm = Timers(ta)
        r = ta.solve_distance(eps=eps, max_iter=50_000_000, time_cap=cap)
        if kind == 'l2':
            w, b = sep_from_soft(ta, r)
            a = acc(w, b, Xt, yt)
        else:
            a = float(np.mean((ta.decision_function(Xt, r) > 0).astype(int) == yt))
        out.update(time=r.time, iters=r.iterations, oracle=ta.col_evals,
                   dist=r.distance, status=r.status, n_drops=ta.n_drops,
                   gap=(r.distance - r.lower_bound) / r.distance, acc=a)
        out.update(tm.breakdown(r.time))
        out.update(tm.counters())
        out.update(step_kinds=dict(ta.step_kinds),
                   marks=_marks_from_trace(ta.trace, ta.trace_cols, marks),
                   evictions=sum(getattr(c, 'evictions', 0)
                                 for c in (ta._colV, ta._colW)))
        if solver == 'auto':
            hist = ta.k_history
            etas = [e for _, _, e, _ in hist if np.isfinite(e)]
            out.update(k_final=ta.block_size,
                       k_median=float(np.median([kk for _, kk, _, _ in hist])) if hist else float('nan'),
                       eta_hat=float(np.median(etas)) if etas else float('nan'))
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is bytes on macOS and kilobytes on Linux
    out['peak_rss_gb'] = ru / 1024 ** 3 if sys.platform == 'darwin' else ru / 1024 ** 2
    return out


def summarise(rows):
    from full_battery import ci95
    print(f"{'cell':12s} {'solver':9s} {'time (s)':>14s} {'scan':>6s} {'col':>6s} "
          f"{'step':>6s} {'other':>6s} {'iters':>7s} {'cols':>6s} {'drops':>6s} "
          f"{'peak GB':>8s} status")
    cells = sorted({r['cell'] for r in rows}, key=lambda c: (c not in CELLS, c))
    order = {s: i for i, s in enumerate(ORDER)}
    for cell in cells:
        for solver in sorted({r['solver'] for r in rows if r['cell'] == cell},
                             key=lambda s: order.get(s, 99)):
            rs = [r for r in rows if r['cell'] == cell and r['solver'] == solver]
            ts = [r['time'] for r in rs]
            m, h = ci95(ts)
            def mean(key):
                v = [r.get(key) for r in rs if r.get(key) is not None]
                return float(np.mean(v)) if v else float('nan')
            print(f"{cell:12s} {solver:9s} {m:7.1f} ± {h:4.1f} "
                  f"{mean('t_scan'):6.1f} {mean('t_column'):6.1f} "
                  f"{mean('t_step'):6.1f} {mean('t_other'):6.1f} "
                  f"{mean('iters'):7.0f} {mean('oracle'):6.0f} "
                  f"{mean('n_drops'):6.0f} {mean('peak_rss_gb'):8.2f} "
                  f"{','.join(sorted({r['status'] for r in rs}))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='data')
    ap.add_argument('--cells', nargs='*', default=CELLS)
    ap.add_argument('--solvers', nargs='*', default=SOLVERS)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--out', default='results/step_profile.json')
    ap.add_argument('--opts', default='{}',
                    help='JSON run options: eps, cap, cache_max, n_sub, marks')
    ap.add_argument('--tag', default='',
                    help='label stored with each row; rows are resumed per tag')
    ap.add_argument('--single', nargs=3, metavar=('CELL', 'SOLVER', 'SEED'),
                    help='internal: run one configuration and print JSON')
    a = ap.parse_args()
    OPTS.update(json.loads(a.opts))
    if a.single:
        cell, solver, seed = a.single
        print(json.dumps(run_one(cell, solver, int(seed), a.data_dir)))
        return
    out = Path(a.out)
    rows = json.load(open(out)) if out.exists() else []
    done = {(r['cell'], r['solver'], r['seed'], r.get('tag', '')) for r in rows}
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1')
    for cell in a.cells:
        for solver in a.solvers:
            for seed in range(a.seeds):
                if (cell, solver, seed, a.tag) in done:
                    continue
                cmd = [sys.executable, str(HERE / 'step_profile.py'), '--single',
                       cell, solver, str(seed), '--data-dir', a.data_dir,
                       '--opts', a.opts]
                p = subprocess.run(cmd, env=env, capture_output=True, text=True)
                if p.returncode != 0:
                    print(p.stderr, file=sys.stderr)
                    raise SystemExit(f'{cell} {solver} seed {seed} failed')
                r = json.loads(p.stdout.strip().splitlines()[-1])
                r['tag'] = a.tag
                rows.append(r)
                out.parent.mkdir(parents=True, exist_ok=True)
                json.dump(rows, open(out, 'w'), indent=1)
                print(f"{cell:12s} {solver:9s} seed {seed}: {r['time']:.1f} s "
                      f"{r['iters']} it {r['status']} peak {r['peak_rss_gb']:.2f} GB",
                      flush=True)
    summarise(rows)


if __name__ == '__main__':
    main()
