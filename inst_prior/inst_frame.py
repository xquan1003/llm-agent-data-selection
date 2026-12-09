"""INST witness analysis on ai-fol decision traces.

For each human INST decision (∃-formula k, variable v) we ask which variables are
supported by matching the instance against literals already in the goal, at three
levels of strictness, and how well simple look-back cues pick v among them.

Levels (the ∃ prefix chain and inner ∃ are metavariables; ∀-bound vars never match):
  lenient : some literal of the instance is complementary to a goal literal
  branch  : some SPLIT branch of the instance closes completely (all its literals
            closed, one consistent assignment) -- e.g. the A-branch of A(v) ∧ ¬B(v)
  full    : the whole instance closes at once

Usage: frame2.py TRACE_ROOT OUT.parquet [CAP] [SEED]
"""
import sys, importlib.util, collections
from pathlib import Path
import numpy as np, pandas as pd
spec = importlib.util.spec_from_file_location('traces', __import__('os').environ.get('AIFOL', __import__('os').path.expanduser('~/ai-fol')) + '/python/aifol/data/traces.py')
T = importlib.util.module_from_spec(spec); sys.modules['traces'] = T; spec.loader.exec_module(T)
_PRED, _NOT, _AND, _OR, _BOT, _FA, _EX = 1, 4, 5, 6, 9, 10, 11
_NODE, _BOUND, _FIXED = 1, 2, 3; P = (1 << 30) - 1
INST = 1; MAXT = 1024; BUDGET = 200000
class Budget(Exception): pass
STEPS = [0]

class Dec:
    def __init__(s, t):
        s.k = t.nodes['kind'].to_numpy(); s.a = t.nodes['a'].to_numpy(); s.b = t.nodes['b'].to_numpy()
    def args(s, bits):
        out = []
        while bits >> 30 == _NODE:
            n = bits & P; vb = int(s.a[n]); out.append((vb >> 30, vb & P)); bits = int(s.b[n])
        return out
    def lit(s, f):
        k = int(s.k[f]); sign = True
        if k == _NOT:
            f = int(s.a[f]) & P; k = int(s.k[f]); sign = False
        if k != _PRED: return None
        ar = s.args(int(s.b[f]))
        if any(tag != _FIXED for tag, _ in ar): return None
        return (int(s.a[f]), sign, tuple(x for _, x in ar))
    def tree(s, f):
        """∃x.φ -> tree of φ. labels: ints for ∃ binders (0 = the instantiated one), 'U' for ∀."""
        nxt = [1]
        def go(g, env):
            k = int(s.k[g])
            if k == _EX:
                lab = nxt[0]; nxt[0] += 1
                return ('E', go(int(s.a[g]) & P, env + (lab,)))
            if k == _FA: return ('A', go(int(s.a[g]) & P, env + ('U',)))
            if k in (_AND, _OR):
                return ('&' if k == _AND else '|', go(int(s.a[g]) & P, env), go(int(s.b[g]) & P, env))
            sign = True
            if k == _NOT:
                h = int(s.a[g]) & P
                if int(s.k[h]) != _PRED: return ('X',)
                g, sign = h, False
            elif k != _PRED: return ('X',)
            ar = []
            for tag, x in s.args(int(s.b[g])):
                if tag == _BOUND:
                    lab = env[len(env) - 1 - x]
                    if lab == 'U': return ('X',)
                    ar.append(('m', lab))
                else: ar.append(('v', x))
            return ('L', int(s.a[g]), sign, tuple(ar))
        assert int(s.k[f]) == _EX
        sys.setrecursionlimit(100000)
        return go(int(s.a[f]) & P, (0,))

class Goal:
    """literals in the goal, indexed by (pred, sign) -> [(args, position)]"""
    def __init__(s, dec, g):
        s.ix = collections.defaultdict(list)
        for pos, f in enumerate(g):
            l = dec.lit(int(f))
            if l: s.ix[(l[0], l[1])].append((l[2], pos))
    def comp(s, lit, th):
        """extensions of th under which literal lit has a complement in the goal.
        th: dict meta->var plus '_pos' = newest goal position used."""
        _, p, sg, ar = lit; out = []
        for br, pos in s.ix.get((p, not sg), ()):
            STEPS[0] += 1
            if STEPS[0] > BUDGET: raise Budget
            if len(br) != len(ar): continue
            t2 = dict(th); ok = True
            for x, y in zip(ar, br):
                if x[0] == 'v':
                    if x[1] != y: ok = False; break
                else:
                    if t2.get(x[1], y) != y: ok = False; break
                    t2[x[1]] = y
            if ok:
                t2['_pos'] = max(t2.get('_pos', -1), pos); out.append(t2)
        return out

def anylit(t, G):
    out = []; st = [t]
    while st:
        n = st.pop()
        if n[0] == 'L': out += G.comp(n, {})
        elif n[0] in '&|': st += [n[1], n[2]]
        elif n[0] in 'EA': st.append(n[1])
    return out

def dedup(ths):
    seen = {}
    for th in ths:
        key = frozenset((k, v) for k, v in th.items() if k != '_pos')
        if key not in seen or th['_pos'] > seen[key]['_pos']: seen[key] = th
    return list(seen.values())[:MAXT]

def closes(t, G, th):
    """assignments extending th under which t closes completely"""
    c = t[0]
    if c == 'L': return G.comp(t, th)
    if c == 'E': return closes(t[1], G, th)
    if c in 'AX': return []
    if c == '|': return dedup(closes(t[1], G, th) + closes(t[2], G, th))
    out = []
    for t1 in closes(t[1], G, th):
        out += closes(t[2], G, t1)
        if len(out) >= MAXT: break
    return dedup(out)

def branch(t, G):
    """assignments under which some SPLIT branch of t closes completely"""
    c = t[0]
    if c == 'L': return G.comp(t, {})
    if c == 'E': return branch(t[1], G)
    if c in 'AX': return []
    if c == '|': return (branch(t[1], G) + branch(t[2], G))[:MAXT]
    return (closes(t[1], G, {}) + closes(t[2], G, {}) + branch(t[1], G) + branch(t[2], G))[:4 * MAXT]

def cands(ths):
    """var -> newest goal position among assignments binding the instantiated var"""
    c = {}
    for th in ths:
        if 0 in th: c[th[0]] = max(c.get(th[0], -1), th['_pos'])
    return c

def run(part, cap, seed):
    t = T.Trace.open(part); dec = Dec(t); D = t.decisions
    move = D['move'].to_numpy(); kk = D['k'].to_numpy(); vv = D['v'].to_numpy(); nv = D['nv'].to_numpy()
    par = D['parent'].to_numpy(); claim = D['claim'].to_numpy(); first = t.claims['first_decision'].to_numpy()
    absparent = np.where(par >= 0, first[claim].astype(np.int64) + par.astype(np.int64), -1).astype(np.int64)
    idx = np.flatnonzero(move == INST)
    if cap and len(idx) > cap: idx = np.sort(np.random.default_rng(seed).choice(idx, cap, replace=False))
    trees = {}; rows = []
    for r in idx:
        g = t.goal(r); f = int(g[kk[r]]); v = int(vv[r]); n = int(nv[r])
        if f not in trees: trees[f] = dec.tree(f)
        tr = trees[f]; G = Goal(dec, g)
        # look back: variables of the last 3 ancestor INSTs on this branch
        prev = []; q = absparent[r]
        while q >= 0 and len(prev) < 3:
            if move[q] == INST: prev.append(int(vv[q]))
            q = absparent[q]
        rec = dict(part=Path(part).name, claim=int(claim[r]), row=int(r), nv=n,
                   gpos=int(kk[r]), glen=len(g), newest_var=(v == n - 1), prev_var=v in prev)
        for lev, fn in (('len', lambda: anylit(tr, G)), ('br', lambda: branch(tr, G)), ('full', lambda: closes(tr, G, {}))):
            STEPS[0] = -10**9 if lev == 'len' else 0
            try: ths = fn(); rec[f'{lev}_ok'] = True
            except Budget: ths = []; rec[f'{lev}_ok'] = False
            c = cands(ths)
            rec[f'{lev}_n'] = len(c); rec[f'{lev}_hit'] = v in c; rec[f'{lev}_uniq'] = (list(c) == [v])
            if c:
                rec[f'{lev}_pick_var'] = (max(c) == v)                                   # newest variable
                rec[f'{lev}_pick_fact'] = (max(c, key=lambda x: (c[x], x)) == v)        # newest matched fact
                pc = [x for x in c if x in prev]
                rec[f'{lev}_pick_prev'] = (max(pc) == v) if pc else (max(c) == v)       # used in last INSTs
            else:
                rec[f'{lev}_pick_var'] = rec[f'{lev}_pick_fact'] = rec[f'{lev}_pick_prev'] = False
        rows.append(rec)
    print(Path(part).name, len(rows), flush=True)
    return pd.DataFrame(rows)

def summary(d):
    r = {'n': len(d), 'nv median': d.nv.median(), 'chance 1/nv': (1 / d.nv).mean(),
         'newest var overall': d.newest_var.mean(), 'v used in last 3 INSTs': d.prev_var.mean()}
    for lev in ('len', 'br', 'full'):
        r[f'{lev}: over budget'] = 1 - d[f'{lev}_ok'].mean()
        h = d[f'{lev}_hit']
        r[f'{lev}: v among matches'] = h.mean(); r[f'{lev}: only v'] = d[f'{lev}_uniq'].mean()
        r[f'{lev}: cands median (when hit)'] = d.loc[h, f'{lev}_n'].median() if h.any() else np.nan
        r[f'{lev}: random among matches'] = (h / d[f'{lev}_n'].clip(lower=1)).mean()
        for k in ('var', 'fact', 'prev'): r[f'{lev}: pick {k}'] = d[f'{lev}_pick_{k}'].mean()
    return pd.Series(r)

if __name__ == '__main__':
    root = Path(sys.argv[1]); out = sys.argv[2]
    cap = int(sys.argv[3]) if len(sys.argv) > 3 else 0; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    parts = [p for p in sorted(root.iterdir()) if (p / 'decisions.arrow').exists()]
    d = pd.concat([run(p, cap, seed) for p in parts], ignore_index=True); d.to_parquet(out)
    print(root, 'parts', len(parts), 'cap', cap, 'seed', seed)
    print(summary(d).round(3).to_string())
