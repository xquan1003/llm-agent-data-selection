#!/usr/bin/env python3
"""Recompute the paper's proof-search results (Tables 3 and 5) from the per-claim search logs.

Read-only, standard library only, no GPU, no ai-fol needed:

    python3 scripts/demo_results.py

Every search ran on the 2,539 test claims with a budget of 1,000 expansions per claim.
A claim counts as proved only if the proof was found AND accepted by the checker (proved=1 and checked=1).
"""
import csv
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OURS = ROOT / "test_eval" / "search"                    # Hard-Negative model, with and without the INST prior
TEAM = ROOT / "test_eval" / "search_baselines"         # all other models

MODELS = [  # (name in the paper, claims.csv)
    ("Hard-Negative agent", OURS / "v5_m8"),
    ("  + INST prior (2,1,2)", OURS / "v5_m8_pA"),
    ("  + INST prior (1,0.5,1)", OURS / "v5_m8_pA2"),
    ("Start (M0)", TEAM / "test_b1000_u0_r0"),
    ("Uniform, seed 0", TEAM / "test_b1000_u0_r8"),
    ("Uniform, seed 1", TEAM / "test_b1000_u1_r8"),
    ("Uniform, seed 2", TEAM / "test_b1000_u2_r8"),
    ("Decision-Rule agent", TEAM / "test_b1000_v4b_m8"),
    ("Decision-Rule, round 4", TEAM / "test_b1000_v4b_m4"),
    ("Theorem-Rule agent", TEAM / "test_b1000_v3_m8"),
    ("No model", TEAM / "test_b1000_uniform"),
]


def load(folder):
    rows = csv.DictReader(open(folder / "claims.csv", encoding="utf-8"))
    return {(r["part"], r["claim"]): (r["proved"] == "1" and r["checked"] == "1", r["origin"]) for r in rows}


def mcnemar(b, c):
    """Exact two-sided McNemar test on the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


ref_name, ref = MODELS[0][0], load(MODELS[0][1])
print(f"{'model':26s} {'proved':>6s} {'NAMED':>5s} {'BETA':>5s} {'MEET':>5s}   vs {ref_name}: only-HN only-other  p")
for name, folder in MODELS:
    res = load(folder)
    keys = res.keys() & ref.keys()
    proved = sum(p for p, _ in res.values())
    by = {o: sum(p for p, oo in res.values() if oo == o) for o in ("NAMED", "BETA", "MEET")}
    b = sum(ref[k][0] and not res[k][0] for k in keys)
    c = sum(res[k][0] and not ref[k][0] for k in keys)
    pair = "" if name == ref_name else f"{b:7d} {c:10d}  {mcnemar(b, c):.2g}"
    print(f"{name:26s} {proved:6d} {by['NAMED']:5d} {by['BETA']:5d} {by['MEET']:5d}   {pair}   (of {len(res)})")
