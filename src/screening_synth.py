"""Screening on the synthetic two-cloud data with the guarded block solver
and the screening radius analysed in the paper (shrink_radius='ball').

Same instances as src/shrink_benchmark.py (which used the earlier
single-pair solver and the legacy radius): two Gaussian clouds of 5,000
points each, the second shifted by k times the larger empirical diameter.
  A: k = 1.2, d in {100, 300, 1000, 2000, 5000, 10000}, eps in {1e-3, 1e-5},
     two seeds;
  B: d = 1000, k in {1.2, 1.4, 1.6, 1.9}, eps = 1e-5, one seed.
Each run (screening off / on) is a fresh subprocess, one at a time.

Usage:
  OMP_NUM_THREADS=1 python3 src/screening_synth.py --out results/screening_synth.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DIMS = [100, 300, 1000, 2000, 5000, 10000]
KS = [1.2, 1.4, 1.6, 1.9]


def configs():
    for eps in (1e-3, 1e-5):
        for d in DIMS:
            for t in range(2):
                yield dict(part='A', eps=eps, d=d, k=1.2, rng=2000 + 31 * t + d)
    for k in KS:
        yield dict(part='B', eps=1e-5, d=1000, k=k, rng=int(k * 100))


def run_one(cfg, shrink, radius, every=25):
    from data import generate_two_balls
    from triangle_algorithm import EnhancedTriangleAlgorithm
    V, W = generate_two_balls(cfg['d'], 5000, cfg['k'],
                              rng=np.random.default_rng(cfg['rng']))
    ta = EnhancedTriangleAlgorithm(V, W, step_mode='block', block_size=16,
                                   zigzag_strategy='pairwise', seed=0,
                                   shrink=shrink, shrink_every=every,
                                   shrink_radius=radius)
    n0 = ta.n + ta.m
    events = []
    t0 = time.perf_counter()
    orig_compact = ta._compact
    it_box = [0]
    orig_step = ta._step

    def step(*a_, **kw_):
        it_box[0] += 1
        return orig_step(*a_, **kw_)

    def compact(keepV, keepW):
        events.append(dict(t=time.perf_counter() - t0, it=it_box[0],
                           alive_before=ta.n + ta.m,
                           alive_after=int(keepV.sum() + keepW.sum())))
        return orig_compact(keepV, keepW)
    ta._compact, ta._step = compact, step
    r = ta.solve_distance(eps=cfg['eps'], max_iter=200_000)
    return dict(cfg, shrink=shrink, radius=radius, every=every,
                compactions=events, time=r.time,
                iters=r.iterations, dist=r.distance,
                gap=(r.distance - r.lower_bound) / r.distance,
                status=r.status, n_total=n0, alive=ta.n + ta.m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/screening_synth.json')
    ap.add_argument('--radius', choices=['legacy', 'ball'], default='ball')
    ap.add_argument('--single', help='internal: JSON config to run')
    ap.add_argument('--shrink', type=int, default=0)
    ap.add_argument('--every', type=int, default=25)
    ap.add_argument('--everys', type=int, nargs='*', default=None,
                    help='controlled sweep: screening frequencies to run')
    ap.add_argument('--radii', nargs='*', default=None)
    a = ap.parse_args()
    if a.single:
        print(json.dumps(run_one(json.loads(a.single), bool(a.shrink), a.radius,
                                 a.every)))
        return
    out = Path(a.out)
    rows = json.load(open(out)) if out.exists() else []
    key = lambda r: (r['part'], r['eps'], r['d'], r['k'], r['rng'], r['shrink'],
                     r.get('radius') if r['shrink'] else None,
                     r.get('every', 25) if r['shrink'] else None)
    radii = a.radii or [a.radius]
    everys = a.everys or [a.every]
    confs = [(False, None, None)] + [(True, rd, ev) for rd in radii for ev in everys]
    done = {key(r) for r in rows}
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1')
    for cfg in configs():
        for sh, rd, ev in confs:
            if key(dict(cfg, shrink=sh, radius=rd, every=ev)) in done:
                continue
            cmd = [sys.executable, str(HERE / 'screening_synth.py'), '--single',
                   json.dumps(cfg), '--shrink', str(int(sh)),
                   '--radius', rd or radii[0], '--every', str(ev or 25)]
            p = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if p.returncode != 0:
                print(p.stderr, file=sys.stderr)
                raise SystemExit(f'{cfg} {sh} failed')
            row = json.loads(p.stdout.strip().splitlines()[-1])
            rows.append(row)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(rows, indent=1))
            print(f"{row['part']} eps={row['eps']:g} d={row['d']} k={row['k']} "
                  f"shrink={sh} {row['time']:.2f}s it={row['iters']} "
                  f"alive={row['alive']}/{row['n_total']} dist={row['dist']:.6f} "
                  f"{row['status']}", flush=True)
    # speed-up summary
    for part in ('A', 'B'):
        for eps in (1e-3, 1e-5):
            sp = []
            for cfg in configs():
                if cfg['part'] != part or cfg['eps'] != eps:
                    continue
                r0 = [r for r in rows if key(r) == key(dict(cfg, shrink=False))]
                r1 = [r for r in rows if key(r) == key(dict(cfg, shrink=True))]
                if r0 and r1:
                    sp.append(r0[0]['time'] / r1[0]['time'])
            if sp:
                print(f"part {part} eps={eps:g}: speed-up {min(sp):.2f}-{max(sp):.2f}")


if __name__ == '__main__':
    main()
