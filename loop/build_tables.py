"""One pass over the traces: the lemma table and the fixed evaluation samples.

    python loop/build_tables.py [--named 12] [--other 3] [--seed 0]

Writes
  data/tables/lemmas.parquet   one row per (part, lemma index): name, synthetic, is_def, and how often the
                               training pool's proofs cite it (in this part; by name over all parts)
  data/samples/diag.parquet    the decisions every round scores on the diagnosis set (part, claim, row, ...)
  data/samples/select.parquet  the same for the selection set
A sample holds, per claim, up to --named usable decisions of a hand-written theorem and up to --other of any
other claim, drawn once. Usable: INST, SPLIT or CITE with a goal of at most 1,024 formulas (what training
can draw). data/tables/claims.parquet must exist (the claim tags joined with the split).
"""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import db
from common import SAMPLES, TABLES, part_names, read_arrow

ap = argparse.ArgumentParser()
ap.add_argument("--named", type=int, default=12)
ap.add_argument("--other", type=int, default=3)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)

con = db.connect()
info = {(p, c): (s, o, h, g) for p, c, s, o, h, g in db.rows(con, 
    f"select part, claim, agent_split, origin, half, grp from '{TABLES / 'claims.parquet'}' where outcome = 'ok'"
)}

lem_rows, by_name = [], Counter()
samples = {"diag": [], "select": []}
for part in part_names():
    claims = read_arrow(part, "claims", ["name", "outcome", "first_decision", "decisions"])
    names = claims["name"].to_pylist()
    first = claims["first_decision"].to_numpy()
    d = read_arrow(part, "decisions", ["claim", "move", "lemma", "goal"])
    claim = d["claim"].to_numpy()
    move = d["move"].to_numpy()
    lemma = d["lemma"].to_numpy()
    width = np.diff(d["goal"].combine_chunks().offsets.to_numpy())
    split = np.array([info.get((part, n), ("", "", 0, ""))[0] for n in names])
    # Lemma citations by the training pool's proofs.
    lem = read_arrow(part, "lemmas", ["name", "synthetic", "defines"])
    n_lem = lem.num_rows
    cited = (move == 2) & (split[claim] == "train")
    cnt = np.bincount(lemma[cited], minlength=n_lem)
    lnames, syn = lem["name"].to_pylist(), lem["synthetic"].to_numpy(zero_copy_only=False)
    for i in np.flatnonzero(cnt):
        if not syn[i]:
            by_name[lnames[i]] += int(cnt[i])
    lem_rows.append((part, lnames, syn, lem["defines"].to_numpy() >= 0, cnt))
    # The evaluation samples.
    usable = np.isin(move, (1, 2, 4)) & (width <= 1024)
    for which in samples:
        ids = np.flatnonzero(split == which)
        if not len(ids):
            continue
        r = np.flatnonzero(usable & np.isin(claim, ids))
        order = np.argsort(claim[r], kind="stable")
        r = r[order]
        cs, start, count = np.unique(claim[r], return_index=True, return_counts=True)
        for c, s, n in zip(cs, start, count):
            _, origin, half, grp = info[(part, names[c])]
            k = min(n, a.named if origin == "NAMED" else a.other)
            for x in np.sort(rng.choice(r[s:s + n], k, replace=False)):
                samples[which].append((part, names[c], int(x), int(x - first[c]), origin, int(half), grp, int(n)))
    print(part, n_lem, {k: len(v) for k, v in samples.items()}, flush=True)

TABLES.mkdir(parents=True, exist_ok=True)
SAMPLES.mkdir(parents=True, exist_ok=True)
pq.write_table(pa.table({
    "part": pa.array([p for p, ln, *_ in lem_rows for _ in ln]).dictionary_encode(),
    "lemma": np.concatenate([np.arange(len(ln), dtype=np.int32) for _, ln, *_ in lem_rows]),
    "name": [n for _, ln, *_ in lem_rows for n in ln],
    "synthetic": np.concatenate([s for _, _, s, _, _ in lem_rows]),
    "is_def": np.concatenate([x for _, _, _, x, _ in lem_rows]),
    "cites_part": np.concatenate([c for *_, c in lem_rows]).astype(np.int32),
    "cites_all": np.concatenate([np.where(s, c, [by_name[n] for n in ln]) for _, ln, s, _, c in lem_rows]).astype(np.int32),
}), TABLES / "lemmas.parquet", compression="zstd")
for which, rows in samples.items():
    cols = list(zip(*rows))
    pq.write_table(pa.table({"part": cols[0], "claim": cols[1], "row": np.array(cols[2], dtype=np.int64),
                             "step": np.array(cols[3], dtype=np.int32), "origin": cols[4],
                             "half": np.array(cols[5], dtype=np.int8), "grp": cols[6],
                             "claim_usable": np.array(cols[7], dtype=np.int32)}),
                   SAMPLES / f"{which}.parquet", compression="zstd")
    print(which, len(rows), "decisions of", len({(r[0], r[1]) for r in rows}), "claims;",
          Counter(r[4] == "NAMED" for r in rows))
