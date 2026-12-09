"""Where does the policy get INST wrong? (11/23)

An INST move is (EXISTS formula k of the goal, witness variable v): an old variable, or a fresh one. The
policy picks among all such pairs (n_inst candidates). This script splits the INST decisions of the diag set
by the static features in Hao's diag tables and compares, per bucket:
  top1_in   the human move ranks first among INST candidates (rank_in_kind == 0)
  nll_in    -ln p(human move | INST) = nll + ln p_inst
  chance    mean 1 / n_inst; ln_n = mean ln n_inst (the nll of guessing uniformly)
  sym       the symbolic baseline (inst_feat_rank == 0: no candidate closes more literals; ties count as a win)
for the common start (uniform s0 round 0), the three uniform lines at round 8 and Hao's v4b round 8.

  python inst_anatomy.py            (from anywhere; reads the repo's diag.parquet files)
"""
import numpy as np
import pandas as pd
from pathlib import Path

R = Path(__file__).resolve().parents[1]
W = R / 'data/uniform_eval'
MODELS = {'r0': W / 'w_uniform_s0/round0/diag.parquet', 'u0': W / 'w_uniform_s0/round8/diag.parquet',
          'u1': W / 'w_uniform_s1/round8/diag.parquet', 'u2': W / 'w_uniform_s2/round8/diag.parquet',
          'v4b': R / 'runs/v4b_opus_s0/round8/eval/diag.parquet'}
STATIC = ['part', 'row', 'claim', 'origin', 'grp', 'n_inst', 'goal_width', 'nv', 'n_exists', 'k_from_end',
          'v_is_fresh', 'inst_closes', 'inst_closes_w', 'inst_feat_rank', 'step_frac']

base = None
for m, f in MODELS.items():
    d = pd.read_parquet(f)
    d = d[d.kind == 'INST']
    if base is None:
        base = d[STATIC].copy()
    x = d[['part', 'row']].copy()
    x[f't1_{m}'] = (d.rank_in_kind == 0).astype(float).values
    x[f'nl_{m}'] = (d.nll + np.log(d.p_inst.clip(1e-12))).values
    x[f'pk_{m}'] = (-np.log(d.p_inst.clip(1e-12))).values
    base = base.merge(x, on=['part', 'row'])
d = base
d['chance'] = 1 / d.n_inst
d['ln_n'] = np.log(d.n_inst)
d['sym'] = (d.inst_feat_rank == 0).astype(float)
d['uni_t1'] = d[['t1_u0', 't1_u1', 't1_u2']].mean(1)
d['uni_nl'] = d[['nl_u0', 'nl_u1', 'nl_u2']].mean(1)
d['n_formulas'] = d.n_inst / (d.nv + 1)   # INST candidates per witness: roughly how many formulas can take a witness
print(f'INST decisions in the diag set: {len(d)} (of 12,617 decisions)\n')


def table(by, title, order=None):
    g = d.groupby(by, observed=True)
    t = pd.DataFrame({
        'n': g.size(),
        'cands': g.n_inst.median(),
        'chance%': 100 * g.chance.mean(),
        'sym%': 100 * g.sym.mean(),
        'r0%': 100 * g.t1_r0.mean(),
        'uni%': 100 * g.uni_t1.mean(),
        'v4b%': 100 * g.t1_v4b.mean(),
        'ln_n': g.ln_n.mean(),
        'nll_r0': g.nl_r0.mean(),
        'nll_uni': g.uni_nl.mean(),
        'nll_v4b': g.nl_v4b.mean(),
    })
    if order is not None:
        t = t.reindex(order)
    print(f'## {title}')
    print(t.round(1).to_string())
    print()


table(lambda i: 'all', 'all INST')
table('origin', 'by origin')
d['witness'] = np.where(d.v_is_fresh, 'fresh variable', 'old variable')
table('witness', 'by witness: fresh or old variable')
d['formula'] = pd.cut(d.k_from_end, [-1, 0, 2, 5, 1e9], labels=['newest (0)', '1-2', '3-5', 'older (6+)'])
table('formula', 'by formula age (k_from_end: formulas added after it)')
d['cand_b'] = pd.cut(d.n_inst, [0, 2, 5, 10, 20, 50, 1e9], labels=['1-2', '3-5', '6-10', '11-20', '21-50', '51+'])
table('cand_b', 'by number of INST candidates')
d['nv_b'] = pd.cut(d.nv, [-1, 2, 5, 10, 20, 1e9], labels=['0-2', '3-5', '6-10', '11-20', '21+'])
table('nv_b', 'by variables in use (nv)')
d['closes'] = np.where(d.inst_closes > 0, 'instance closes a literal', 'closes nothing')
table('closes', 'by whether the human instance closes a goal literal')
d['symwin'] = np.where(d.sym == 1, 'symbolic baseline ranks it first', 'symbolic baseline misses')
table('symwin', 'by the symbolic baseline')
table(['witness', 'formula'], 'witness x formula age')
table(['origin', 'witness'], 'origin x witness')

# How much of the INST loss sits in each witness x formula cell (share of total in-kind nll, uniform round 8).
d['cell'] = d.witness + ' / ' + d.formula.astype(str)
s = d.groupby('cell').uni_nl.sum()
print('## share of the INST in-kind nll (uniform round 8), by witness / formula age')
print((100 * s / s.sum()).sort_values(ascending=False).round(1).to_string())
print()
# Did 18,000 steps of uniform training move each cell? (in-kind top1 and nll, round 0 -> round 8)
g = d.groupby('cell')
print('## learning: round 0 -> uniform round 8 -> v4b round 8 (in-kind top1 % / nll)')
print(pd.DataFrame({'n': g.size(), 't1 r0': 100 * g.t1_r0.mean(), 't1 uni': 100 * g.uni_t1.mean(),
                    't1 v4b': 100 * g.t1_v4b.mean(), 'nll r0': g.nl_r0.mean(), 'nll uni': g.uni_nl.mean(),
                    'nll v4b': g.nl_v4b.mean()}).round(2).to_string())
