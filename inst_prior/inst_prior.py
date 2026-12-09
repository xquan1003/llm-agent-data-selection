"""A symbolic prior for INST candidates, to add to a policy's INST scores.

For an INST candidate (k, v) of a goal, three 0/1 features:

  newest   k is the goal's last EXISTS formula (the human picks it 83% of the time)
  match    a "frame" match: some literal of the instance, with the EXISTS chain and inner EXISTS binders as
           metavariables, is complementary to a literal already in the goal (FORALL-bound places never match)
  best     among the variables that match formula k, v is the one whose matched goal literal comes last (then
           the larger v)

bonus(k, v) = a*newest + b*match + c*best, in nats. "Rule A" (newest EXISTS, then best) is the top candidate
when the policy's scores are flat and a > b + c > 0 or similar; on the diag set it is right 35.2% of the time.

stale: optional, with dedup=True. A candidate whose instance's literals that depend on v only (no other
metavariable) are all in the goal already, with the same sign, gets no match / best bonus: it was most likely
instantiated before (the engine does not drop repeated INSTs).

Only numpy. The graph is any object with the node arrays kind, a, b (aifol.model.graph.NodeGraph, or a trace's
nodes); node ids never change, so formula trees are cached by id while the graph grows (Formulas.extend).
"""
from __future__ import annotations

import collections
import sys

import numpy as np

# cpp/store/ids.h (aifol.model.graph)
PRED, NOT, AND, OR, FORALL, EXISTS = 1, 4, 5, 6, 10, 11
TAG_NODE, TAG_BOUND, TAG_FIXED = 1, 2, 3
MASK = (1 << 30) - 1


class _Budget(Exception):
    pass


class FramePrior:
    def __init__(self, graph, a: float = 0.0, b: float = 0.0, c: float = 0.0, budget: int = 20000,
                 dedup: bool = True):
        """budget: unification steps per EXISTS formula and goal; past it the formula gets no match."""
        self.graph, self.w = graph, np.array([a, b, c], dtype=np.float32)
        self.budget, self.dedup = budget, dedup
        self._trees: dict[int, tuple] = {}
        self._sums: dict[int, list] = {}  # _summary per EXISTS formula
        self._memo: dict[tuple, dict] = {}  # _go's (node, referenced binders) -> literal counts
        self._fds: dict[int, int] = {}  # _fd per node
        self.n_full = 0  # formulas that needed _summary_full
        self._lits: dict[int, tuple | None] = {}
        self.stats = collections.Counter()
        sys.setrecursionlimit(max(sys.getrecursionlimit(), 100000))

    # Nodes.

    def _args(self, bits: int) -> list[tuple[int, int]]:
        g, out = self.graph, []
        while bits >> 30 == TAG_NODE:
            n = bits & MASK
            vb = int(g.a[n])
            out.append((vb >> 30, vb & MASK))
            bits = int(g.b[n])
        return out

    def _lit(self, f: int) -> tuple | None:
        """(pred, positive, fixed args) of a goal literal, else None."""
        if f in self._lits:
            return self._lits[f]
        g, out, sign, x = self.graph, None, True, f
        k = int(g.kind[x])
        if k == NOT:
            x, sign = int(g.a[x]) & MASK, False
            k = int(g.kind[x])
        if k == PRED:
            ar = self._args(int(g.b[x]))
            if all(t == TAG_FIXED for t, _ in ar):
                out = (int(g.a[x]), sign, tuple(v for _, v in ar))
        self._lits[f] = out
        return out

    def _tree(self, f: int) -> tuple:
        """EXISTS x. phi -> phi as a tree; metavariable labels are ints (0 = the instantiated one), 'U' is a
        FORALL-bound place. Leaves: ('L', pred, positive, args) with args ('m', label) or ('v', variable)."""
        if f in self._trees:
            return self._trees[f]
        g, nxt = self.graph, [1]

        def go(x: int, env: tuple) -> tuple:
            k = int(g.kind[x])
            if k == EXISTS:
                lab = nxt[0]
                nxt[0] += 1
                return ('E', go(int(g.a[x]) & MASK, env + (lab,)))
            if k == FORALL:
                return ('A', go(int(g.a[x]) & MASK, env + ('U',)))
            if k in (AND, OR):
                return ('&' if k == AND else '|', go(int(g.a[x]) & MASK, env), go(int(g.b[x]) & MASK, env))
            sign = True
            if k == NOT:
                y = int(g.a[x]) & MASK
                if int(g.kind[y]) != PRED:
                    return ('X',)
                x, sign = y, False
            elif k != PRED:
                return ('X',)
            ar = []
            for t, v in self._args(int(g.b[x])):
                if t == TAG_BOUND:
                    lab = env[len(env) - 1 - v]
                    if lab == 'U':
                        return ('X',)
                    ar.append(('m', lab))
                else:
                    ar.append(('v', v))
            return ('L', int(g.a[x]), sign, tuple(ar))

        assert int(g.kind[f]) == EXISTS
        t = go(int(g.a[f]) & MASK, (0,))
        self._trees[f] = t
        return t

    MEMO_MAX = 2_000_000

    def _summary(self, f: int) -> list[tuple]:
        """The literals of _tree(f) as distinct (pred, positive, args, count), each literal's metavariables renumbered
        by first occurrence (0 stays 0). Matching depends only on these and the counts (the budget), so candidates()
        gives the same result as with _leaves(_tree(f)). Built from the DAG with a memo on (node, binder pattern):
        _tree unfolds shared subterms, ~4e8 nodes for the select sample's ZF-Induct.Datatypes.3 (Hao, 11/30)."""
        if f in self._sums:
            return self._sums[f]
        g, memo, fd = self.graph, self._memo, self._fd
        if len(memo) > self.MEMO_MAX:
            memo.clear()
        assert int(g.kind[f]) == EXISTS
        body = int(g.a[f]) & MASK
        if fd(body) > 1:  # a bound variable past f's own binder: _tree's indexing, exactly (never seen so far)
            self.n_full += 1  # not in self.stats, which is printed as the original prints it
            lits = self._summary_full(body)
        else:
            lits = self._go(body, (0,) if fd(body) else ())
        out = [(p, sg, ar, n) for (p, sg, ar), n in lits.items()]
        self._sums[f] = out
        return out

    def _go(self, x: int, suf: tuple) -> dict:
        """{literal: count} below x. suf: the binders above x that x refers to (the last fd(x) of them), each 0 (the
        instantiated one), 'U' (FORALL) or 'm' (an inner EXISTS: _tree gives each its own label, so they are pairwise
        distinct). The literals below x depend on nothing else, hence the memo key."""
        key = (x, suf)
        r = self._memo.get(key)
        if r is not None:
            return r
        g, fd = self.graph, self._fd
        k = int(g.kind[x])
        if k == EXISTS or k == FORALL:
            c = int(g.a[x]) & MASK
            fc = fd(c)
            s = suf + ('m' if k == EXISTS else 'U',)
            r = self._go(c, s[len(s) - fc:] if fc else ())
        elif k == AND or k == OR:
            ca, cb = int(g.a[x]) & MASK, int(g.b[x]) & MASK
            fa, fb = fd(ca), fd(cb)
            left = self._go(ca, suf[len(suf) - fa:] if fa else ())
            right = self._go(cb, suf[len(suf) - fb:] if fb else ())
            r = dict(left)
            for lit, n in right.items():
                r[lit] = r.get(lit, 0) + n
        else:
            r = self._leaf_counts(x, k, suf)
        self._memo[key] = r
        return r

    def _fd(self, x: int) -> int:
        """How many binders above x the literals below x refer to (1 + the largest free de Bruijn index; 0 if none)."""
        r = self._fds.get(x)
        if r is not None:
            return r
        g = self.graph
        k = int(g.kind[x])
        if k == EXISTS or k == FORALL:
            r = max(self._fd(int(g.a[x]) & MASK) - 1, 0)
        elif k == AND or k == OR:
            r = max(self._fd(int(g.a[x]) & MASK), self._fd(int(g.b[x]) & MASK))
        else:
            y = int(g.a[x]) & MASK if k == NOT else x
            ky = int(g.kind[y])
            r = max((v + 1 for t, v in self._args(int(g.b[y])) if t == TAG_BOUND), default=0) if ky == PRED else 0
        self._fds[x] = r
        return r

    def _leaf_counts(self, x: int, k: int, suf: tuple) -> dict:
        """_tree's leaf for node x (kind k) as {(pred, positive, canonical args): 1}, or {} for an 'X' leaf. suf ends
        with the binder of de Bruijn index 0; metavariables are renumbered by first occurrence (0 stays 0)."""
        g, sign = self.graph, True
        if k == NOT:
            y = int(g.a[x]) & MASK
            if int(g.kind[y]) != PRED:
                return {}
            x, sign = y, False
        elif k != PRED:
            return {}
        ar, canon, n = [], {}, len(suf)
        for t, v in self._args(int(g.b[x])):
            if t == TAG_BOUND:
                lab = suf[n - 1 - v]
                if lab == 'U':
                    return {}
                ar.append(('m', 0) if lab == 0 else ('m', canon.setdefault(v, len(canon) + 1)))
            else:
                ar.append(('v', v))
        return {(int(g.a[x]), sign, tuple(ar)): 1}

    def _summary_full(self, body: int) -> dict:
        """_summary with the whole binder list, indexed as in _tree (a negative index wraps the same way)."""
        g = self.graph

        def go(x: int, env: tuple) -> dict:
            k = int(g.kind[x])
            if k == EXISTS or k == FORALL:
                return go(int(g.a[x]) & MASK, env + ('m' if k == EXISTS else 'U',))
            if k == AND or k == OR:
                r = dict(go(int(g.a[x]) & MASK, env))
                for lit, n in go(int(g.b[x]) & MASK, env).items():
                    r[lit] = r.get(lit, 0) + n
                return r
            sign, y = True, x
            if k == NOT:
                y = int(g.a[x]) & MASK
                if int(g.kind[y]) != PRED:
                    return {}
                sign = False
            elif k != PRED:
                return {}
            ar, canon, n = [], {}, len(env)
            for t, v in self._args(int(g.b[y])):
                if t == TAG_BOUND:
                    i = n - 1 - v
                    lab = env[i]
                    if lab == 'U':
                        return {}
                    ar.append(('m', 0) if lab == 0 else ('m', canon.setdefault(i % n, len(canon) + 1)))
                else:
                    ar.append(('v', v))
            return {(int(g.a[y]), sign, tuple(ar)): 1}

        return go(body, (0,))

    @staticmethod
    def _leaves(t: tuple) -> list[tuple]:
        out, st = [], [t]
        while st:
            n = st.pop()
            if n[0] == 'L':
                out.append(n)
            elif n[0] in '&|':
                st += [n[1], n[2]]
            elif n[0] in 'EA':
                st.append(n[1])
        return out

    # One goal.

    def candidates(self, goal: np.ndarray) -> tuple[dict[int, dict[int, int]], int]:
        """{k: {v: newest matched goal position}} for each EXISTS position k, and the newest EXISTS position
        (-1 if none)."""
        kinds = self.graph.kind[goal]
        ex = np.flatnonzero(kinds == EXISTS)
        if not len(ex):
            return {}, -1
        ix: dict[tuple, list] = collections.defaultdict(list)
        present = set()
        for pos, f in enumerate(goal.tolist()):
            lit = self._lit(f)
            if lit:
                ix[(lit[0], lit[1])].append((lit[2], pos))
                present.add(lit)
        out = {}
        for k in ex.tolist():
            summ = self._summary(int(goal[k]))
            leaves = [('L', p, sg, ar) for p, sg, ar, _ in summ]
            c = {}
            try:
                # _tree's loop counted one step per (literal occurrence, goal literal) and gave up past the budget
                if sum(n * len(ix.get((p, not sg), ())) for p, sg, _, n in summ) > self.budget:
                    raise _Budget
                for _, p, sg, ar in leaves:
                    for br, pos in ix.get((p, not sg), ()):
                        if len(br) != len(ar):
                            continue
                        th = {}
                        for x, y in zip(ar, br):
                            if x[0] == 'v':
                                if x[1] != y:
                                    break
                            elif th.setdefault(x[1], y) != y:
                                break
                        else:
                            if 0 in th and c.get(th[0], -1) < pos:
                                c[th[0]] = pos
            except _Budget:
                self.stats['over_budget'] += 1
                c = {}
            if self.dedup and c:
                only0 = [(p, sg, ar) for _, p, sg, ar in leaves if all(x[0] == 'v' or x[1] == 0 for x in ar)
                         and any(x[0] == 'm' for x in ar)]
                if only0:
                    for v in list(c):
                        if all((p, sg, tuple(v if x[0] == 'm' else x[1] for x in ar)) in present
                               for p, sg, ar in only0):
                            del c[v]
                            self.stats['stale'] += 1
            out[k] = c
            self.stats['formulas'] += 1
        return out, int(ex[-1])

    def features(self, goal: np.ndarray, ik: np.ndarray, iv: np.ndarray) -> np.ndarray:
        """[n, 3] uint8: newest, match, best for the candidates (ik[i], iv[i]) of `goal`."""
        n = len(ik)
        out = np.zeros((n, 3), dtype=np.uint8)
        if not n:
            return out
        cands, newest = self.candidates(goal)
        out[:, 0] = ik == newest
        for k, c in cands.items():
            if not c:
                continue
            at = ik == k
            out[at & np.isin(iv, np.fromiter(c, dtype=np.int64)), 1] = 1
            out[at & (iv == max(c, key=lambda x: (c[x], x))), 2] = 1
        return out

    def bonus(self, goal: np.ndarray, ik: np.ndarray, iv: np.ndarray) -> np.ndarray:
        """[n] float32 nats to add to the candidates' scores."""
        return self.features(goal, ik, iv).astype(np.float32) @ self.w
