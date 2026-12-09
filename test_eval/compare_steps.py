"""Paired comparison of the test-sample scores: per model the totals, and for each pair the difference in score
(mean over theorems of their mean nll) and top1, with a bootstrap over theorem groups.

    python test_eval/compare_steps.py A B [C ...]     (names of test_eval/scores/NAME.parquet)
"""
import json
import sys
from pathlib import Path

import numpy as np

import db

HERE = Path(__file__).resolve().parent
names = sys.argv[1:]
con = db.connect()
for n in names:
    db.run(con, f"create table t_{n} as select part, claim, row, grp, origin, kind, nll, (rank = 0)::int top1, "
                f"ln(1 + rank_in_kind) rk from '{HERE / 'scores' / (n + '.parquet')}'")


def totals(n, where="true"):
    s = db.one(con, f"select avg(m) from (select avg(nll) m from t_{n} where {where} group by part, claim)")[0]
    t = db.one(con, f"select avg(top1), count(*) from t_{n} where {where}")
    return s, t[0], t[1]


rows = {}
for n in names:
    r = {}
    for lab, w in [("all", "true"), ("named", "origin = 'NAMED'"), ("CITE", "kind = 'CITE'"),
                   ("INST", "kind = 'INST'"), ("SPLIT", "kind = 'SPLIT'"),
                   ("named CITE", "origin = 'NAMED' and kind = 'CITE'"), ("named INST", "origin = 'NAMED' and kind = 'INST'")]:
        s, t, k = totals(n, w)
        r[lab] = {"score": round(s, 4), "top1": round(t, 4), "decisions": k}
    rows[n] = r
    print(n, json.dumps({k: (v["score"], round(v["top1"] * 100, 1)) for k, v in r.items()}))


def paired(a, b, where="true", boot=2000, seed=0):
    """b minus a: per theorem mean nll and per-decision top1, summed per group, bootstrap over groups."""
    q = (f"select x.grp, x.part, x.claim, avg(y.nll - x.nll) dn, sum(y.top1 - x.top1) dt, count(*) k "
         f"from t_{a} x join t_{b} y using (part, claim, row) where {where.replace('origin', 'x.origin').replace('kind', 'x.kind')} "
         f"group by x.grp, x.part, x.claim")
    r = db.rows(con, q)
    grp = {}
    for g, _, _, dn, dt, k in r:
        e = grp.setdefault(g, [0.0, 0, 0.0, 0])
        e[0] += dn; e[1] += 1; e[2] += dt; e[3] += k
    a_ = np.array(list(grp.values()), dtype=float)
    sn, cn, st, ck = a_[:, 0], a_[:, 1], a_[:, 2], a_[:, 3]
    d_score, d_top1 = sn.sum() / cn.sum(), st.sum() / ck.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a_), (boot, len(a_)))
    bs = sn[idx].sum(1) / cn[idx].sum(1)
    bt = st[idx].sum(1) / ck[idx].sum(1)
    q = lambda x: [round(float(np.quantile(x, 0.025)), 4), round(float(np.quantile(x, 0.975)), 4)]
    return {"d_score": round(d_score, 4), "ci_score": q(bs), "d_top1": round(d_top1, 4), "ci_top1": q(bt),
            "groups": len(a_), "theorems": int(cn.sum()), "decisions": int(ck.sum())}


pairs = {}
base = names[0]
for b in names[1:]:
    for lab, w in [("all", "true"), ("named", "origin = 'NAMED'")]:
        pairs[f"{b} - {base} ({lab})"] = p = paired(base, b, w)
        print(f"{b} - {base} ({lab})", p)
(HERE / "compare_steps.json").write_text(json.dumps({"totals": rows, "pairs": pairs}, indent=1))
