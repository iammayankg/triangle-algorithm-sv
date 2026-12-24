"""Evaluate the explicit bounds of Theorems 1 and 2 on a tiny instance.

Two small point sets in the plane, so that the pyramidal width of the atom
set A = {v_i - w_j} can be computed exactly as the facial distance of
Pena and Rodriguez (2019): the minimum over proper faces F of conv(A) of
dist(conv(A on F), conv(A off F)).  The guarded block solver (exact scan,
two-sided schedule, k = 16) is then run with screening every iteration
(radius of the paper), and the observed contraction, drop count and
screening activation are compared with rho = (delta/M)^2/16, the
iteration bound of Corollary 1 and H = tau^4/(648 R^2 L^4) of Theorem 2.

Usage: python3 src/bound_example.py --out results/bound_example.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parent))
from triangle_algorithm import EnhancedTriangleAlgorithm  # noqa: E402


def hull_dist(P, Q):
    """Distance between conv(P) and conv(Q) (small QP, SLSQP)."""
    n, m = len(P), len(Q)
    def f(x):
        z = x[:n] @ P - x[n:] @ Q
        return 0.5 * z @ z
    def g(x):
        z = x[:n] @ P - x[n:] @ Q
        return np.concatenate([P @ z, -(Q @ z)])
    x0 = np.concatenate([np.full(n, 1 / n), np.full(m, 1 / m)])
    cons = [dict(type='eq', fun=lambda x: x[:n].sum() - 1),
            dict(type='eq', fun=lambda x: x[n:].sum() - 1)]
    r = minimize(f, x0, jac=g, bounds=[(0, 1)] * (n + m), constraints=cons,
                 method='SLSQP', options=dict(ftol=1e-15, maxiter=2000))
    return float(np.sqrt(2 * r.fun)), r.x


def facial_distance(A, tol=1e-9):
    """Pyramidal width of a planar atom set as its facial distance."""
    hull = ConvexHull(A)
    faces = [[i] for i in hull.vertices]
    for (a, b) in hull.simplices:
        e = A[b] - A[a]
        nrm = np.array([-e[1], e[0]]) / np.linalg.norm(e)
        on = np.flatnonzero(np.abs((A - A[a]) @ nrm) <= tol)
        faces.append(list(on))
    best, arg = np.inf, None
    for F in faces:
        off = np.setdiff1d(np.arange(len(A)), F)
        d, _ = hull_dist(A[F], A[off])
        if d < best:
            best, arg = d, F
    return best, arg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=3)
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--k', type=int, default=16)
    ap.add_argument('--out', default='results/bound_example.json')
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    V = rng.standard_normal((a.n, 2)) * 0.6 + np.array([3.5, 0.0])
    W = rng.standard_normal((a.n, 2)) * 0.6
    A = (V[:, None, :] - W[None, :, :]).reshape(-1, 2)
    delta, face = facial_distance(A)
    M = max(np.linalg.norm(u - w) for u in A for w in A)
    R = float(np.max(np.linalg.norm(A, axis=1)))
    LV = max(np.linalg.norm(u - w) for u in V for w in V)
    LW = max(np.linalg.norm(u - w) for u in W for w in W)
    L = max(LV, LW)
    dstar, x = hull_dist(V, W)
    zs = x[:a.n] @ V - x[a.n:] @ W
    sV = V @ zs; sW = W @ zs
    tauV = sV - sV.min(); tauW = sW.max() - sW
    taus = np.concatenate([tauV, tauW])
    tau = float(taus[taus > 1e-7].min())
    rho = (delta / M) ** 2 / 16
    H = tau ** 4 / (648 * R ** 2 * L ** 4)
    k = a.k
    zeta = 2 * k + 1

    ta = EnhancedTriangleAlgorithm(V, W, step_mode='block', block_size=k,
                                   zigzag_strategy='pairwise', seed=0,
                                   prioritized=False, shrink=True,
                                   shrink_every=1, shrink_min_frac=1e-12,
                                   shrink_radius='ball')
    removed = []
    orig = ta._compact
    it_box = {'it': 0}
    def compact(kV, kW):
        nrem = int((~kV).sum() + (~kW).sum())
        if nrem:
            removed.append((len(ta.trace), nrem))
        return orig(kV, kW)
    ta._compact = compact
    ta.trace = []
    r = ta.solve_distance(eps=1e-9, max_iter=100_000)
    tr = np.array(ta.trace)          # it, t, UB, LB
    h = 0.5 * (tr[:, 2] ** 2 - dstar ** 2)
    h0 = float(h[0])
    nonface = int((taus > 1e-7).sum())
    ratios = h[1:] / np.maximum(h[:-1], 1e-300)
    ok = (h[:-1] > 1e-13)
    worst = float(ratios[ok].max()) if ok.any() else float('nan')
    t_H = int(np.argmax(h < H)) if (h < H).any() else None
    T_bound_H = 2 + zeta / rho * np.log(max(1.0, h0 / H))
    eps_c = 1e-3
    hc = eps_c ** 2 * dstar ** 4 / (8 * R ** 2)
    T_bound_c = 2 + zeta / rho * np.log(h0 / hc)
    gap = (tr[:, 2] - tr[:, 3]) / tr[:, 2]
    t_c = int(np.argmax(gap <= eps_c)) if (gap <= eps_c).any() else None
    out = dict(seed=a.seed, n=a.n, k=k, delta=delta, M=M, R=R, L=L, dstar=dstar,
               tau=tau, nonface_points=nonface, rho=rho, H=H, h0=h0,
               iterations=int(r.iterations), status=r.status,
               steps=ta.step_kinds,
               worst_ratio_h=worst, one_minus_rho=1 - rho,
               t_h_below_H=t_H, bound_t_H=float(T_bound_H),
               removed=removed, removed_total=int(sum(x for _, x in removed)),
               t_cert_1e3=t_c, bound_t_cert_1e3=float(T_bound_c))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    for kk, vv in out.items():
        print(f'{kk}: {vv}')


if __name__ == '__main__':
    main()
