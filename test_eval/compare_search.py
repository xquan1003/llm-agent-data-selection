"""Proof-search results on the test claims: proved counts per model and paired McNemar tests.
Ours: test_eval/search/NAME/claims.csv; the teammate's: test_eval/search_baselines/test_b1000_NAME/
claims.csv in this repo.

    python test_eval/compare_search.py ours:v5_m8 team:u0_r8 ... [--parts=A,B,C]
"""
import csv
import json
import sys
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM = HERE / "search_baselines"   # the other models' results
args = [a for a in sys.argv[1:] if not a.startswith("--parts")]
parts = next((a.split("=", 1)[1].split(",") for a in sys.argv[1:] if a.startswith("--parts=")), None)


def load(spec):
    src, name = spec.split(":", 1)
    f = HERE / "search" / name / "claims.csv" if src == "ours" else TEAM / f"test_b1000_{name}" / "claims.csv"
    rows = {(r["part"], r["claim"]): r for r in csv.DictReader(open(f, encoding="utf-8"))}
    if parts:
        rows = {k: v for k, v in rows.items() if k[0] in parts}
    return spec, rows


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


models = [load(s) for s in args]
common = set.intersection(*[set(r) for _, r in models])
print("claims in common:", len(common))
ok = lambda r: r["checked"] == "1"
out = {"counts": {}, "pairs": {}}
for s, r in models:
    c = {"all": sum(ok(r[k]) for k in common), "searched": len(common)}
    for o in ("NAMED", "BETA", "MEET"):
        ks = [k for k in common if r[k]["origin"] == o]
        c[o] = f"{sum(ok(r[k]) for k in ks)} / {len(ks)}"
    out["counts"][s] = c
    print(s, c)
for i, (sa, ra) in enumerate(models):
    for sb, rb in models[i + 1:]:
        b = sum(ok(ra[k]) and not ok(rb[k]) for k in common)
        c = sum(ok(rb[k]) and not ok(ra[k]) for k in common)
        out["pairs"][f"{sa} vs {sb}"] = {"only_a": b, "only_b": c, "p": round(mcnemar(b, c), 4)}
        print(f"{sa} vs {sb}: only A {b}, only B {c}, p = {mcnemar(b, c):.4f}")
tag = "_parts" if parts else ""
(HERE / f"compare_search{tag}.json").write_text(json.dumps(out, indent=1))
