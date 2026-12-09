"""The held-out test claims' decision sample, built like data/samples/diag/select (loop/build_tables.py):
per claim up to 12 usable decisions of a hand-written theorem and up to 3 of any other claim, drawn once (seed 0).

    python test_eval/build_test_sample.py test_eval/test.parquet
"""
import sys
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import db
from common import TABLES, part_names, read_arrow

NAMED, OTHER = 12, 3
rng = np.random.default_rng(0)
con = db.connect()
info = {(p, c): (o, h, g) for p, c, o, h, g in db.rows(con,
    f"select part, claim, origin, half, grp from '{TABLES / 'claims.parquet'}' "
    f"where outcome = 'ok' and agent_split = 'test'")}
rows = []
for part in part_names():
    claims = read_arrow(part, "claims", ["name", "first_decision"])
    names = claims["name"].to_pylist()
    first = claims["first_decision"].to_numpy()
    ids = np.array([i for i, n in enumerate(names) if (part, n) in info], dtype=np.int64)
    if not len(ids):
        continue
    d = read_arrow(part, "decisions", ["claim", "move", "goal"])
    claim = d["claim"].to_numpy()
    move = d["move"].to_numpy()
    width = np.diff(d["goal"].combine_chunks().offsets.to_numpy())
    usable = np.isin(move, (1, 2, 4)) & (width <= 1024)
    r = np.flatnonzero(usable & np.isin(claim, ids))
    r = r[np.argsort(claim[r], kind="stable")]
    cs, start, count = np.unique(claim[r], return_index=True, return_counts=True)
    for c, s, n in zip(cs, start, count):
        origin, half, grp = info[(part, names[c])]
        k = min(n, NAMED if origin == "NAMED" else OTHER)
        for x in np.sort(rng.choice(r[s:s + n], k, replace=False)):
            rows.append((part, names[c], int(x), int(x - first[c]), origin, int(half), grp, int(n)))
    print(part, len(rows), flush=True)

cols = list(zip(*rows))
pq.write_table(pa.table({"part": cols[0], "claim": cols[1], "row": np.array(cols[2], dtype=np.int64),
                         "step": np.array(cols[3], dtype=np.int32), "origin": cols[4],
                         "half": np.array(cols[5], dtype=np.int8), "grp": cols[6],
                         "claim_usable": np.array(cols[7], dtype=np.int32)}), sys.argv[1], compression="zstd")
print("test", len(rows), "decisions of", len({(r[0], r[1]) for r in rows}), "claims;",
      Counter(r[4] == "NAMED" for r in rows))
