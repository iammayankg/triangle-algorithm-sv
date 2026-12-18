"""Offline replay of a column-access trace under any cache policy.

The solver's access sequence does not depend on the cache (a recomputed
column is identical), so one traced run per (cell, solver, seed) is enough
to compare every policy and budget, including Belady's OPT, which needs
the future and so only exists offline.

Policies: 'lru', 'lfu', 'cert-dead', 'cert-slack' (same rules as
column_cache.py, so an online run and its replay give the same misses)
and 'opt' (Belady: evict the column whose next use is furthest away).

Compaction drops free their slot in every policy at no cost.

Also reported per trace (budget-independent):
  compulsory   distinct columns ever requested (= misses of an unbounded
               cache, the floor for every policy)
  cached_then_dead  columns computed and later certified dead: the
               only ones certified eviction can act on (0 = C1 is empty)
  dead_rows    mean fraction of a column's rows that the latest screening
               had already certified dead (but not yet compacted) when the
               column was first computed: the share of first-time column
               work that continuous row masking (C3) could skip.
"""

from __future__ import annotations

import heapq
from collections import OrderedDict

import numpy as np

from column_cache import ACCESS, DROP, SCREEN, Trace

REPLAY_POLICIES = ('lru', 'lfu', 'cert-dead', 'cert-slack', 'opt')


def _slack_lookup(trace, s):
    sV, sW, _, _ = trace.screens[s]
    return sV, sW


def replay(trace: Trace, budget, policy):
    """Return the number of misses of `policy` with `budget` columns
    (None = unbounded)."""
    if policy == 'opt':
        return _replay_opt(trace, budget)
    cols: OrderedDict[int, None] = OrderedDict()
    freq: dict[int, int] = {}
    slack = None          # (sV, sW) of the latest screening
    misses = 0
    for kind, v in trace.events:
        if kind == SCREEN:
            slack = _slack_lookup(trace, v)
            continue
        if kind == DROP:
            cols.pop(v, None)
            continue
        freq[v] = freq.get(v, 0) + 1
        if v in cols:
            cols.move_to_end(v)
            continue
        misses += 1
        cols[v] = None
        if budget is None or len(cols) <= budget:
            continue
        victim = None
        if policy in ('cert-dead', 'cert-slack') and slack is not None:
            best = -np.inf
            for k in cols:
                if k == v:
                    continue
                arr = slack[k % 2]
                s = arr[k // 2]
                if np.isnan(s):
                    continue
                if policy == 'cert-dead' and not s > 0.0:
                    continue
                if s > best:
                    best, victim = s, k
        if victim is None and policy == 'lfu':
            victim = min((k for k in cols if k != v),
                         key=lambda k: freq.get(k, 0))
        if victim is None:
            for k in cols:
                if k != v:
                    victim = k
                    break
        del cols[victim]
    return misses


def _replay_opt(trace, budget):
    ev = trace.events
    INF = len(ev) + 1
    nxt = [INF] * len(ev)
    last: dict[int, int] = {}
    for t in range(len(ev) - 1, -1, -1):
        kind, v = ev[t]
        if kind == ACCESS:
            nxt[t] = last.get(v, INF)
            last[v] = t
        elif kind == DROP:
            last.pop(v, None)        # never used again after a drop
    cache: dict[int, int] = {}       # key -> its next use
    heap: list[tuple[int, int]] = []  # (-next_use, key), lazy
    misses = 0
    for t, (kind, v) in enumerate(ev):
        if kind == DROP:
            cache.pop(v, None)
            continue
        if kind != ACCESS:
            continue
        if v not in cache:
            misses += 1
            if budget is not None and len(cache) >= budget:
                while True:
                    nu, k = heapq.heappop(heap)
                    if cache.get(k) == -nu:
                        del cache[k]
                        break
        cache[v] = nxt[t]
        heapq.heappush(heap, (-nxt[t], v))
    return misses


def compulsory(trace):
    return len({v for k, v in trace.events if k == ACCESS})


def dead_row_fraction(trace):
    """Mean share of certified-dead live rows at each first-time column."""
    seen = set()
    live = dead = None
    fracs = []
    for kind, v in trace.events:
        if kind == SCREEN:
            sV, sW, lV, lW = trace.screens[v]
            nl = int(lV.sum() + lW.sum())
            nd = int(np.nansum(sV > 0) + np.nansum(sW > 0))
            live, dead = nl, nd
        elif kind == ACCESS and v not in seen:
            seen.add(v)
            fracs.append(0.0 if live in (None, 0) else dead / live)
    return float(np.mean(fracs)) if fracs else 0.0


def cached_then_dead(trace):
    """Columns that were computed and later certified dead by a screening:
    the only columns certified eviction (C1) can act on."""
    seen, hit = set(), set()
    for kind, v in trace.events:
        if kind == ACCESS:
            seen.add(v)
        elif kind == SCREEN:
            sV, sW, _, _ = trace.screens[v]
            dead = {2 * int(i) for i in np.flatnonzero(sV > 0)}
            dead |= {2 * int(j) + 1 for j in np.flatnonzero(sW > 0)}
            hit |= dead & seen
    return len(hit)


def sweep(trace, fractions=(0.01, 0.05, 0.2, 1.0),
          policies=REPLAY_POLICIES):
    """Misses for every policy at budgets given as fractions of the
    compulsory misses (the columns an unbounded run computes)."""
    comp = compulsory(trace)
    rows = []
    for f in fractions:
        b = max(2, int(round(f * comp)))
        row = dict(fraction=f, budget=b)
        for p in policies:
            row[p] = replay(trace, b, p)
        lru, opt = row.get('lru'), row.get('opt')
        if lru is not None and opt is not None:
            row['lru_over_opt'] = (lru - opt) / opt if opt else 0.0
            for p in ('cert-dead', 'cert-slack'):
                if p in row:
                    row[f'gap_closed_{p}'] = ((lru - row[p]) / (lru - opt)
                                              if lru > opt else float('nan'))
        rows.append(row)
    return dict(compulsory=comp, accesses=trace.n_accesses(),
                screens=len(trace.screens),
                dead_row_fraction=dead_row_fraction(trace),
                cached_then_dead=cached_then_dead(trace), rows=rows)
