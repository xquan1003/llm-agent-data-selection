"""Checks inst_prior.FramePrior against inst_frame_diag.py's rule A on the diag set's INST decisions (11/29).

Rule A: the newest EXISTS formula, then among the variables that frame-match it the one whose matched goal
literal is newest. The human move (k, v) is rule A's pick when k is the newest EXISTS and best = 1.
Prints the hit rate per setting (budget, dedup) and the seconds per goal; diag_frame.parquet's given_pick & newest gives 35.3% (11/29: identical on every decision).

  python inst_prior_check.py [--traces DIR] [--budget N ...] [--out OUT.parquet]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv, _argv = sys.argv[:1], sys.argv
import inst_frame as IF   # the trace loader only
sys.argv = _argv
from inst_prior import FramePrior

R = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument('--traces', default=str(Path.home() / 'cs224v/traces/isa_all_but_constructible'))
ap.add_argument('--frame', default=str(R / 'results/inst_frame/diag_frame.parquet'))
ap.add_argument('--out', default=str(R / 'results/inst_frame/prior_check.parquet'))
a = ap.parse_args()

SETTINGS = [('nobudget', 10**12, False), ('b20k', 20000, False), ('b20k_dedup', 20000, True),
            ('b2k_dedup', 2000, True)]
diag = pd.read_parquet(a.frame)
rows = []
for part, g in diag.groupby('part'):
    t = IF.T.Trace.open(Path(a.traces) / part)
    nodes = type('G', (), {})()
    nodes.kind, nodes.a, nodes.b = (t.nodes[c].to_numpy() for c in ('kind', 'a', 'b'))
    D = t.decisions
    kk, vv = D['k'].to_numpy(), D['v'].to_numpy()
    pri = {name: FramePrior(nodes, budget=bud, dedup=dd) for name, bud, dd in SETTINGS}
    for d in g.itertuples():
        r = int(d.row)
        goal = t.goal(r).astype(np.int64)
        k, v = int(kk[r]), int(vv[r])
        rec = dict(part=part, row=r)
        for name, p in pri.items():
            t0 = time.perf_counter()
            f = p.features(goal, np.array([k]), np.array([v]))[0]
            rec[name + '_s'] = time.perf_counter() - t0
            rec[name + '_newest'], rec[name + '_match'], rec[name + '_best'] = (bool(x) for x in f)
            rec[name + '_ruleA'] = bool(f[0] and f[2])
        rows.append(rec)
    print(part, len(g), {n: dict(p.stats) for n, p in pri.items()}, flush=True)
out = pd.DataFrame(rows).merge(diag[['part', 'row', 'given_pick', 'given_hit', 'origin']], on=['part', 'row'])
out.to_parquet(a.out)
print('INST', len(out))
for name, _, _ in SETTINGS:
    print(f"{name:12s} ruleA {100 * out[name + '_ruleA'].mean():5.1f}%  match {100 * out[name + '_match'].mean():5.1f}%  "
          f"newest {100 * out[name + '_newest'].mean():5.1f}%  s/goal mean {out[name + '_s'].mean():.4f} "
          f"p99 {out[name + '_s'].quantile(.99):.3f} max {out[name + '_s'].max():.2f}")
ref = out['given_pick'] & out['nobudget_newest']
print('reference (diag_frame given_pick & newest):', round(100 * ref.mean(), 1),
      ' agree with nobudget_ruleA:', round(100 * (ref == out['nobudget_ruleA']).mean(), 2), '%')
