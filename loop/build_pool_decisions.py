"""A sample of the training pool's decisions with the features focus rules use (v4).

    python loop/build_pool_decisions.py [--per-claim 6] [--seed 0]

Writes data/tables/pool_decisions.parquet: for every theorem of the training pool (agent_split 'train', outcome
ok), up to --per-claim of its trainable decisions (INST, SPLIT or CITE with a goal of at most 1,024 formulas, what
training can draw), drawn uniformly without replacement. Columns: part, claim, origin, row, kind, goal_width,
k_from_end (INST/SPLIT: formulas added after the one the move acts on; null for CITE), lemma_cites_all and
lemma_synthetic (CITE only), claim_usable (trainable decisions of the theorem), n_drawn (rows kept for it).
A row stands for claim_usable / n_drawn decisions of its theorem, so with a plan's theorem weights and focus
multipliers the script can estimate which share of the training draws falls on any kind of decision
(loop/v4.py plan_mix) without reading 60 million decisions each round.
"""
from __future__ import annotations

import argparse

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import db
from common import MOVE_NAME, TABLES, part_names, read_arrow

ap = argparse.ArgumentParser()
ap.add_argument("--per-claim", type=int, default=6)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)

con = db.connect()
origin = {(p, c): o for p, c, o in db.rows(con, f"select part, claim, origin from '{TABLES / 'claims.parquet'}' "
                                                "where agent_split = 'train' and outcome = 'ok'")}
lem = {}
for p, i, s, n in db.rows(con, f"select part::varchar, lemma, synthetic, cites_all from '{TABLES / 'lemmas.parquet'}'"):
    lem[(p, i)] = (bool(s), int(n))

cols: dict[str, list] = {k: [] for k in ("part", "claim", "origin", "row", "kind", "goal_width", "k_from_end",
                                         "lemma_cites_all", "lemma_synthetic", "claim_usable", "n_drawn")}
for part in part_names():
    names = read_arrow(part, "claims", ["name"])["name"].to_pylist()
    train = np.array([(part, n) in origin for n in names])
    if not train.any():
        continue
    d = read_arrow(part, "decisions", ["claim", "move", "k", "lemma", "goal"])
    claim = d["claim"].to_numpy()
    move = d["move"].to_numpy()
    k = d["k"].to_numpy()
    lemma = d["lemma"].to_numpy()
    width = np.diff(d["goal"].combine_chunks().offsets.to_numpy())
    del d
    usable = np.isin(move, (1, 2, 4)) & (width <= 1024) & train[claim]
    r = np.flatnonzero(usable)
    r = r[np.argsort(claim[r], kind="stable")]
    cs, start, count = np.unique(claim[r], return_index=True, return_counts=True)
    for c, s, n in zip(cs, start, count):
        kk = min(n, a.per_claim)
        for x in np.sort(rng.choice(r[s:s + n], kk, replace=False)):
            mv = int(move[x])
            cols["part"].append(part)
            cols["claim"].append(names[c])
            cols["origin"].append(origin[(part, names[c])])
            cols["row"].append(int(x))
            cols["kind"].append(MOVE_NAME[mv])
            cols["goal_width"].append(int(width[x]))
            cols["k_from_end"].append(int(width[x] - 1 - k[x]) if mv in (1, 4) else None)
            s_, n_ = lem.get((part, int(lemma[x])), (None, None)) if mv == 2 else (None, None)
            cols["lemma_cites_all"].append(n_)
            cols["lemma_synthetic"].append(s_)
            cols["claim_usable"].append(int(n))
            cols["n_drawn"].append(int(kk))
    print(part, len(cs), len(cols["row"]), flush=True)

t = pa.table({
    "part": pa.array(cols["part"]).dictionary_encode(), "claim": cols["claim"],
    "origin": pa.array(cols["origin"]).dictionary_encode(), "row": np.array(cols["row"], dtype=np.int64),
    "kind": pa.array(cols["kind"]).dictionary_encode(), "goal_width": np.array(cols["goal_width"], dtype=np.int32),
    "k_from_end": pa.array(cols["k_from_end"], type=pa.int32()),
    "lemma_cites_all": pa.array(cols["lemma_cites_all"], type=pa.int32()),
    "lemma_synthetic": pa.array(cols["lemma_synthetic"], type=pa.bool_()),
    "claim_usable": np.array(cols["claim_usable"], dtype=np.int32), "n_drawn": np.array(cols["n_drawn"], dtype=np.int16)})
pq.write_table(t, TABLES / "pool_decisions.parquet", compression="zstd")
print("pool_decisions:", t.num_rows, "rows of", len(set(zip(cols["part"], cols["claim"]))), "theorems")
