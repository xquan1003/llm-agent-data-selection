"""Offline grid over the INST prior's weights (a, b, c) from dump_inst_scores.py's two tables (11/29). No GPU.

For each setting, the bonus a*newest + b*match + c*best is added to the featured INST candidates' logits, and per
decision we recompute: the target's rank among INST candidates (exact up to 64 featureless ones above it), and
nll = log Z - target logit over all moves. Prints, per setting, INST top1 / top10 within kind, the mean nll per
kind, and the mean nll over all decisions; the first row (0,0,0) must match evaluate.py's own table.

  python tune_inst_prior.py PREFIX [--grid 0,1,2,4] [--out OUT.csv]
  (PREFIX: --out of dump_inst_scores.py without .parquet; reads PREFIX.inst_dec.parquet, PREFIX.inst_cands.parquet)
"""
import argparse
import itertools

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('prefix')
ap.add_argument('--grid', default='0,1,2,4')
ap.add_argument('--out', default=None)
a = ap.parse_args()
grid = [float(x) for x in a.grid.split(',')]
dec = pd.read_parquet(a.prefix + '.inst_dec.parquet').reset_index(drop=True)
cand = pd.read_parquet(a.prefix + '.inst_cands.parquet')
dec['d'] = np.arange(len(dec))
cand = cand.merge(dec[['part', 'row', 'd']], on=['part', 'row'])
cd, cf, cl, ct = (cand[c].to_numpy() for c in ('d', 'feat', 'logit', 'is_target'))
bits = np.stack([(cf & 1) > 0, (cf & 2) > 0, (cf & 4) > 0], 1).astype(np.float64)
is_inst = dec.kind.to_numpy() == 1
tbits = dec[['t_newest', 't_match', 't_best']].to_numpy().astype(np.float64) * is_inst[:, None]
t_feat = tbits.any(1)
top0 = dec.top0.to_list()
width = max(1, max(len(x) for x in top0))
T0 = np.full((len(dec), width), -np.inf)
for i, x in enumerate(top0):
    T0[i, :len(x)] = x
n = len(dec)
kname = dec.kind.map({1: 'INST', 2: 'CITE', 4: 'SPLIT'}).to_numpy()


def lse_by(idx, x, n):
    m = np.full(n, -np.inf)
    np.maximum.at(m, idx, x)
    s = np.zeros(n)
    np.add.at(s, idx, np.exp(x - m[idx]))
    with np.errstate(divide='ignore'):
        return np.where(s > 0, m + np.log(s), -np.inf)


rows = []
for w in itertools.product(grid, repeat=3):
    w = np.array(w)
    new = cl + bits @ w
    others = ~ct                                        # featured non-targets
    lse_f = lse_by(cd[others], new[others], n)
    t_new = dec.t_logit.to_numpy() + tbits @ w
    # INST mass: featureless pool, featured non-targets, and the target when it is an INST
    lse_inst = np.logaddexp(dec.lse_inst0.to_numpy(), lse_f)
    lse_inst = np.where(is_inst, np.logaddexp(lse_inst, t_new), lse_inst)
    log_z = np.logaddexp(np.logaddexp(lse_inst, dec.lse_split.to_numpy()), dec.lse_cite.to_numpy())
    nll = log_z - t_new
    above_f = np.bincount(cd[others], weights=(new[others] > t_new[cd[others]]), minlength=n)
    above_0 = (T0 > t_new[:, None]).sum(1)
    rk = above_f + above_0
    r = dict(a=w[0], b=w[1], c=w[2])
    ii = is_inst
    r['INST top1'] = 100 * (rk[ii] == 0).mean()
    r['INST top10'] = 100 * (rk[ii] < 10).mean()
    for k in ('INST', 'SPLIT', 'CITE'):
        r[f'nll {k}'] = nll[kname == k].mean()
    r['nll all'] = nll.mean()
    r['p_inst on non-INST'] = np.exp(lse_inst - log_z)[~ii].mean()
    rows.append(r)
res = pd.DataFrame(rows)
print(f'{n} decisions ({is_inst.sum()} INST), {len(cand)} featured INST candidates; '
      f'target featured on {100 * t_feat[is_inst].mean():.1f}% of INST decisions')
print(res.round(3).to_string(index=False))
best = res.sort_values(['INST top10', 'nll all'], ascending=[False, True]).head(10)
print('\nbest by INST top10, then nll all:')
print(best.round(3).to_string(index=False))
if a.out:
    res.to_csv(a.out, index=False)
