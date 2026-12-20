"""Bounded, traced Gram/kernel column cache for the ETA solvers.

Week-1 instrumentation for the certificate-aware caching study.  Nothing in
triangle_algorithm.py changes: `attach(ta, ...)` swaps the solver's two
column dicts (`_colV`, `_colW`) for views onto one shared store and wraps
`_compact` and `_screen_and_compact`.  Every column the solver touches goes
through `_gram_col_V` / `_gram_col_W`, which only use `.get`, item
assignment and (inside `_compact`) `.items()`, so the views need nothing
more.

What it gives you

  * a cache budget in columns (None = unbounded, today's behaviour) with
    the eviction policies 'lru', 'lfu', 'cert-dead' and 'cert-slack';
  * an access trace in *original* point indices, stable across screening
    compactions, plus the screening events (per-point slack) and the
    compaction drops - enough to replay any policy offline, including
    Belady's OPT (see cache_replay.py);
  * col_evals stays the miss counter, so online runs and offline replays
    can be checked against each other.

Evicting a column does not change the iterates: a recomputed column is
bitwise identical to the evicted one until the first screening
compaction, and after it can differ only in the last ulp (BLAS over the
compacted rows versus a slice of the full column).  The solve
(iterations, distance, gap) must match the unbounded run to ~1e-12.  tests/test_column_cache.py
checks this.

Screening slack.  At a screening call with bounds [LB, UB] and
r = sqrt(UB^2 - LB^2), a V point is certified outside the optimal support
when (h.v_i - h.v_min) - r ||v_i - v_min|| > tol (W side symmetric).  We
record s_i = (h.v_i - h.v_min) - r ||v_i - v_min|| - tol for every point:
s_i > 0 means certified dead (unless it carries weight), and a larger
s_i means further from ever becoming a pivot or donor.  'cert-slack'
evicts the cached column with the largest recorded slack first.
"""

from __future__ import annotations

from array import array
from collections import OrderedDict

import numpy as np

POLICIES = ('lru', 'lfu', 'cert-dead', 'cert-slack')

# event kinds in a trace
ACCESS, DROP, SCREEN = 0, 1, 2


def key_of(side, orig):
    """Integer key: V points are even, W points odd (side 0 = V, 1 = W)."""
    return 2 * int(orig) + side


class Events:
    """Packed event log: one int64 per event (value * 4 + kind), about
    8 bytes an event instead of ~100 for a list of tuples.  Behaves like
    a sequence of (kind, value) pairs."""

    def __init__(self, codes=None):
        self.codes = array('q') if codes is None else codes

    def append(self, ev):
        kind, value = ev
        self.codes.append(int(value) * 4 + int(kind))

    def __len__(self):
        return len(self.codes)

    def __getitem__(self, t):
        c = self.codes[t]
        return c & 3, c >> 2

    def __iter__(self):
        for c in self.codes:
            yield c & 3, c >> 2


class Trace:
    """Access trace in original indices.

    events: sequence of (kind, value) (packed, see Events) with kind ACCESS (value = key), DROP
    (value = key removed by a compaction: never accessed again) or SCREEN
    (value = index into `screens`).  screens[k] = (slackV, slackW, liveV,
    liveW) as arrays over *original* indices (NaN for points already
    compacted away)."""

    def __init__(self, n0, m0):
        self.n0, self.m0 = int(n0), int(m0)
        self.events = Events()
        self.screens: list[tuple[np.ndarray, ...]] = []

    def save(self, path, **meta):
        codes = np.frombuffer(self.events.codes, dtype=np.int64)
        arrs = {}
        for s, (sV, sW, lV, lW) in enumerate(self.screens):
            arrs[f'sV{s}'], arrs[f'sW{s}'] = sV, sW
            arrs[f'lV{s}'], arrs[f'lW{s}'] = lV, lW
        np.savez_compressed(path, codes=codes, n0=self.n0,
                            m0=self.m0, n_screens=len(self.screens),
                            meta=np.array(repr(meta)), **arrs)

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False)
        t = Trace(int(z['n0']), int(z['m0']))
        if 'codes' in z:
            t.events = Events(array('q', z['codes'].astype(np.int64).tobytes()))
        else:                       # traces written before 20 Dec 2026
            for k, v in zip(z['kinds'].tolist(), z['vals'].tolist()):
                t.events.append((k, v))
        t.screens = [(z[f'sV{s}'], z[f'sW{s}'], z[f'lV{s}'], z[f'lW{s}'])
                     for s in range(int(z['n_screens']))]
        return t

    def n_accesses(self):
        c = np.frombuffer(self.events.codes, dtype=np.int64)
        return int(np.count_nonzero((c & 3) == ACCESS))


class _Store:
    """Shared column store keyed by key_of(side, orig) with a budget."""

    def __init__(self, budget, policy, trace):
        if policy not in POLICIES:
            raise ValueError(f'policy must be one of {POLICIES}')
        self.budget = None if budget is None else int(budget)
        if self.budget is not None and self.budget < 2:
            raise ValueError('budget must be >= 2 columns (a pairwise step '
                             'holds two columns at once)')
        self.policy = policy
        self.trace = trace
        self.cols: OrderedDict[int, tuple] = OrderedDict()   # LRU order
        self.freq: dict[int, int] = {}
        self.slack: dict[int, float] = {}
        self.paused = False
        self.evictions = 0
        self.peak = 0

    def access(self, key):
        if self.paused:
            return self.cols.get(key)
        if self.trace is not None:
            self.trace.events.append((ACCESS, key))
        self.freq[key] = self.freq.get(key, 0) + 1
        col = self.cols.get(key)
        if col is not None:
            self.cols.move_to_end(key)
        return col

    def insert(self, key, col):
        if self.paused:
            return
        self.cols[key] = col
        self.cols.move_to_end(key)
        if self.budget is not None:
            while len(self.cols) > self.budget:
                self._evict(protect=key)
        self.peak = max(self.peak, len(self.cols))

    def _evict(self, protect):
        victim = None
        if self.policy in ('cert-dead', 'cert-slack') and self.slack:
            best = -np.inf
            for k in self.cols:
                if k == protect:
                    continue
                s = self.slack.get(k, -np.inf)
                if self.policy == 'cert-dead' and not s > 0.0:
                    continue
                if s > best:
                    best, victim = s, k
        if victim is None and self.policy == 'lfu':
            victim = min((k for k in self.cols if k != protect),
                         key=lambda k: self.freq.get(k, 0))
        if victim is None:            # LRU, and the fallback of cert-*
            for k in self.cols:
                if k != protect:
                    victim = k
                    break
        del self.cols[victim]
        self.evictions += 1

    def drop(self, key):
        """Forced removal by a screening compaction (not an eviction)."""
        self.cols.pop(key, None)
        self.slack.pop(key, None)
        if self.trace is not None:
            self.trace.events.append((DROP, key))


class _SideView:
    """dict-like view of one side (V or W) in the solver's current indices."""

    def __init__(self, store, side, ta):
        self.store, self.side, self.ta = store, side, ta

    def _orig(self):
        return self.ta._origV if self.side == 0 else self.ta._origW

    def get(self, i, default=None):
        col = self.store.access(key_of(self.side, self._orig()[i]))
        return default if col is None else col

    def __setitem__(self, i, col):
        self.store.insert(key_of(self.side, self._orig()[i]), col)

    def __contains__(self, i):
        return key_of(self.side, self._orig()[i]) in self.store.cols

    def items(self):
        orig = self._orig()
        inv = {int(o): k for k, o in enumerate(orig)}
        for key, col in list(self.store.cols.items()):
            if key % 2 == self.side:
                k = inv.get(key // 2)
                if k is not None:
                    yield k, col

    def __len__(self):
        return sum(1 for key in self.store.cols if key % 2 == self.side)


def attach(ta, budget=None, policy='lru', record=True):
    """Install a bounded, traced column cache on an ETA instance (before
    solve_distance).  Returns the store; the trace is `store.trace`."""
    if not getattr(ta, 'cache_dots', True):
        raise ValueError('attach needs cache_dots=True')
    trace = Trace(ta.n, ta.m) if record else None
    store = _Store(budget, policy, trace)
    ta._cc_store = store

    def install():
        ta._colV = _SideView(store, 0, ta)
        ta._colW = _SideView(store, 1, ta)

    install()

    compact0 = ta._compact

    def compact(keepV, keepW):
        oldV, oldW = ta._origV.copy(), ta._origW.copy()
        # hand _compact plain dicts in the current (pre-compaction)
        # indices: it updates _origV before it rebuilds the column dicts,
        # so the views could no longer translate indices at that point
        ta._colV = dict(ta._colV.items())
        ta._colW = dict(ta._colW.items())
        compact0(keepV, keepW)          # rebuilds plain dicts, sliced
        newV, newW = ta._colV, ta._colW
        keptV = {int(o) for o in ta._origV}
        keptW = {int(o) for o in ta._origW}
        for o in oldV:
            if int(o) not in keptV:
                store.drop(key_of(0, o))
        for o in oldW:
            if int(o) not in keptW:
                store.drop(key_of(1, o))
        # store the sliced (shorter) columns under their original keys
        for k, col in newV.items():
            key = key_of(0, ta._origV[k])
            if key in store.cols:
                store.cols[key] = col
        for k, col in newW.items():
            key = key_of(1, ta._origW[k])
            if key in store.cols:
                store.cols[key] = col
        install()

    ta._compact = compact

    screen0 = ta._screen_and_compact

    def screen(lb_best):
        _record_slack(ta, store, lb_best)
        screen0(lb_best)

    ta._screen_and_compact = screen
    return store


def _record_slack(ta, store, lb_best):
    """Per-point screening slack, computed exactly as _screen_and_compact
    does but without touching the trace or the miss counter."""
    ub2 = ta.dist2()
    lb = max(lb_best, 0.0)
    r2 = ub2 - lb * lb
    if r2 <= 0.0:
        return
    r = float(np.sqrt(r2)) * (1.0 + 1e-9)
    evals0 = ta.col_evals
    store.paused = True
    try:
        sV = ta.a - ta.b
        i0 = int(np.argmin(sV))
        colVa, _ = ta._gram_col_V(i0)
        dV = np.sqrt(np.maximum(ta.Vsq - 2.0 * colVa + ta.Vsq[i0], 0.0))
        slackV = (sV - sV[i0]) - r * dV - ta.tol
        sW = ta.c - ta.e
        j0 = int(np.argmax(sW))
        _, colWe = ta._gram_col_W(j0)
        dW = np.sqrt(np.maximum(ta.Wsq - 2.0 * colWe + ta.Wsq[j0], 0.0))
        slackW = (sW[j0] - sW) - r * dW - ta.tol
    finally:
        store.paused = False
        ta.col_evals = evals0
    # points with weight (and the references) are never dead
    for i, w in ta.wV.items():
        if w > 0.0:
            slackV[i] = min(slackV[i], 0.0)
    for j, w in ta.wW.items():
        if w > 0.0:
            slackW[j] = min(slackW[j], 0.0)
    slackV[i0] = min(slackV[i0], 0.0)
    slackW[j0] = min(slackW[j0], 0.0)
    for k, o in enumerate(ta._origV):
        store.slack[key_of(0, o)] = float(slackV[k])
    for k, o in enumerate(ta._origW):
        store.slack[key_of(1, o)] = float(slackW[k])
    if store.trace is not None:
        t = store.trace
        fV = np.full(t.n0, np.nan)
        fW = np.full(t.m0, np.nan)
        fV[ta._origV] = slackV
        fW[ta._origW] = slackW
        lV = np.zeros(t.n0, bool)
        lW = np.zeros(t.m0, bool)
        lV[ta._origV] = True
        lW[ta._origW] = True
        t.screens.append((fV, fW, lV, lW))
        t.events.append((SCREEN, len(t.screens) - 1))
