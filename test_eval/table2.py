"""Table 2 of the paper (step-level scores on the held-out test sample) from test_eval/scores/NAME.parquet.

    python test_eval/table2.py            (needs duckdb)

Score: mean negative log-likelihood of the human move, averaged within each theorem, then over theorems.
Top-1: the human move ranks first among all legal moves (rank = 0).
CITE / INST top-1: the human move ranks first among the candidates of its own move kind (rank_in_kind = 0).
The script also prints the CITE / INST top-1 among all moves, for comparison.
"""
from pathlib import Path

import duckdb

SCORES = Path(__file__).resolve().parent / "scores"
MODELS = [("Start (M0, 2k steps)", "m0"), ("Uniform, seed 0", "u0_r8"), ("Uniform, seed 1", "u1_r8"),
          ("Uniform, seed 2", "u2_r8"), ("Decision-Rule agent", "v4b_m8"), ("Hard-Negative agent", "v5_m8")]

con = duckdb.connect()


def one(q):
    return con.execute(q).fetchone()


def score(t, where="true"):
    return one(f"select avg(m) from (select avg(nll) m from {t} where {where} group by part, claim)")[0]


def top1(t, where, col):
    return 100 * one(f"select avg(({col} = 0)::int) from {t} where {where}")[0]


print("| Model | Score | NAMED score | Top-1 | CITE top-1 | INST top-1 | NAMED CITE top-1 "
      "|| all-move: CITE | INST | NAMED CITE |")
for label, name in MODELS:
    t = f"read_parquet('{SCORES / (name + '.parquet')}')"
    if label.startswith("Start"):
        n, c = one(f"select count(*), count(distinct part || '/' || claim) from {t}")
        print(f"({n} decisions from {c} claims)")
    cite, inst, ncite = "kind = 'CITE'", "kind = 'INST'", "origin = 'NAMED' and kind = 'CITE'"
    print(f"| {label} | {score(t):.3f} | {score(t, chr(32).join(['origin', '=', repr('NAMED')])):.3f} "
          f"| {top1(t, 'true', 'rank'):.1f} "
          f"| {top1(t, cite, 'rank_in_kind'):.1f} | {top1(t, inst, 'rank_in_kind'):.1f} "
          f"| {top1(t, ncite, 'rank_in_kind'):.1f} "
          f"|| {top1(t, cite, 'rank'):.1f} | {top1(t, inst, 'rank'):.1f} | {top1(t, ncite, 'rank'):.1f} |")
