"""Runs every function of the loop that talks to DuckDB, on the real tables and M0's evaluation, so that an
API change in duckdb (or in our SQL) fails here and not in the middle of a round.

    python -m pytest loop/test_db.py -q

Needs data/tables/, data/samples/diag.parquet and runs/m0_v03_s0/ (model, samples.parquet, eval/diag.parquet).
Writes only into loop/_test_out/, which it deletes at the end.
"""
from __future__ import annotations

import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import db  # noqa: E402
import agent_tools as T  # noqa: E402
import run_round as R  # noqa: E402
import report_round as RR  # noqa: E402

M0 = common.RUNS / "m0_v03_s0"
DIAG = M0 / "eval" / "diag.parquet"
SAMPLES = M0 / "samples.parquet"
OUT = Path(__file__).resolve().parent / "_test_out"
TH = T.Thresholds()


@pytest.fixture(scope="module", autouse=True)
def out_dir():
    OUT.mkdir(exist_ok=True)
    yield OUT
    shutil.rmtree(OUT, ignore_errors=True)


@pytest.fixture(scope="module")
def con_a():
    return T.stage_a_db(str(DIAG))


@pytest.fixture(scope="module")
def con_confirm():
    return T.confirm_db(str(DIAG))


@pytest.fixture(scope="module")
def con_pool():
    return T.pool_db(str(SAMPLES))


# db.py itself

def test_helpers():
    con = db.connect()
    db.run(con, "create table t as select range i, range % 3 k from range(10)")
    assert db.rows(con, "select count(*) from t") == [(10,)]
    assert db.one(con, "select max(i) from t") == (9,)
    assert db.scalar(con, "select min(i) from t where k = ?", [2]) == 2
    cols, rows = db.head(con, "select i, k from t order by i", 3)
    assert cols == ["i", "k"] and len(rows) == 3
    assert db.dicts(con, "select k, count(*) n from t group by k order by k")[0] == {"k": 0, "n": 4}
    assert db.arrow(con, "select * from t").num_rows == 10
    assert len(db.frame(con, "select * from t")) == 10
    with pytest.raises(db.Error):
        db.rows(con, "select nonexistent from t")


# What the agent can query

def test_stage_a_tables(con_a):
    n_diag = db.scalar(con_a, "select count(*) from diag")
    assert 5000 < n_diag < 12617  # the discover half only
    cols = {c for c, *_ in db.rows(con_a, "describe diag")}
    assert {"grp", "row"}.isdisjoint(cols) and T.DIAG_COLUMNS <= cols | {"part"}
    assert db.scalar(con_a, "select count(*) from lemma") > 1_000_000


def test_run_sql(con_a):
    ok = T.run_sql(con_a, "select kind, count(*) n from diag group by 1 order by 1")
    assert ok.splitlines()[0] == "kind | n" and "CITE" in ok
    assert T.run_sql(con_a, "select avg(top10) from diag").startswith("ERROR")  # the agent sees the message
    assert T.run_sql(con_a, "drop table diag").startswith("ERROR: only SELECT")
    blocked = T.run_sql(con_a, f"select count(*) from '{common.TABLES / 'claims.parquet'}'")
    assert blocked.startswith("ERROR")  # no reading files: the confirm half stays hidden
    many = T.run_sql(con_a, "select * from diag", max_rows=5)
    assert "only the first 5 rows" in many


def test_pool(con_pool):
    n = db.scalar(con_pool, "select count(*) from pool")
    assert 90_000 < n < 100_000
    assert db.scalar(con_pool, "select sum(times_sampled) from pool") > 0  # M0's draws are joined


def test_pool_sums_rounds():
    one = db.scalar(T.pool_db([str(SAMPLES)]), "select sum(times_sampled) from pool")
    two = db.scalar(T.pool_db([str(SAMPLES), str(SAMPLES)]), "select sum(times_sampled) from pool")
    assert two == 2 * one and db.scalar(T.pool_db(None), "select sum(times_sampled) from pool") == 0


def test_history_of():
    r0 = {"round": 0, "diag_discover": {"by_kind_named": []}, "allocation": {"uniform_share": 1.0, "rules": {}},
          "weaknesses": {"W": {"where_sql": "kind = 'CITE'", "metric": "top10",
                               "confirm": {"slice": {"value": 0.1}, "gap": -0.2}}},
          "rules": {"R": {"weakness": "W", "hypothesis": "h", "weight_sql": "1", "prediction": {}}},
          "pilots": {"R": {"before": 1, "rule": 2, "uniform": 3, "steps": 300}}}
    h = R.history_of([r0], {"predictions": {"R": {"held": True}}, "rollback": False})
    assert h[0]["rules"]["R"]["hypothesis"] == "h" and h[0]["pilots"]["R"]["rule"] == 2
    assert h[-1]["check_at_the_start_of_this_round"]["predictions"]["R"]["held"] is True
    assert R.history_of([], {}) == []
    json.dumps(h)


# The checks

def test_weakness_accept_and_refuse(con_confirm):
    card = T.check_weakness(con_confirm, {"name": "W", "where_sql": "kind = 'CITE' and lemma_cites_all <= 2",
                                          "metric": "top10", "explanation": "test"}, TH)
    assert card["confirm"]["gap"] < -0.1 and card["confirm"]["gap_ci95"][1] < 0
    for bad in ("claim like 'ZF%'", "kind = 'CITE'; drop table diag", "rank > 3", "no_such_column = 1"):
        with pytest.raises(T.Rejected):
            T.check_weakness(con_confirm, {"name": "X", "where_sql": bad, "metric": "top10"}, TH)
    with pytest.raises(T.Rejected):  # valid words, wrong SQL
        T.check_weakness(con_confirm, {"name": "X", "where_sql": "kind = = 'CITE'", "metric": "top10"}, TH)


def test_rule_accept_and_refuse(con_pool):
    weak = {"W": {"name": "W"}}
    pred = {"slice_sql": "kind = 'CITE' and lemma_cites_all <= 2", "metric": "top10", "at_least": 0.1}
    card = T.check_rule(con_pool, {"name": "R", "weakness": "W", "hypothesis": "t", "prediction": pred,
                                   "weight_sql": "case when coalesce(min_lemma_freq, 99) <= 2 then 5.0 else 1.0 end"},
                        weak, TH)
    assert card["pool"]["claims_with_weight"] > 1000
    for expr in ("1.0", "case when origin = 'NOPE' then 1 else 0 end", "n_cite - 100", "null", "bogus * 2"):
        with pytest.raises(T.Rejected):
            T.check_rule(con_pool, {"name": "R", "weakness": "W", "weight_sql": expr, "prediction": pred}, weak, TH)


def test_allocation():
    new, base = {"R": {}, "Q": {}}, {"B": 0.2}
    ok = T.check_allocation({"uniform_share": 0.6, "rules": [{"rule": "R", "share": 0.2}]}, new, base, TH)
    assert ok["rules"] == {"B": 0.2, "R": 0.2} and ok["new"] == {"R": 0.2} and ok["uniform_share"] == 0.6
    piloted = T.check_allocation({"uniform_share": 0.45, "rules": [{"rule": "R", "share": 0.35}]}, new, base, TH, {"R"})
    assert piloted["rules"]["R"] == 0.35
    for bad, b in (({"uniform_share": 0.55, "rules": [{"rule": "R", "share": 0.25}]}, base),   # above the cap
                   ({"uniform_share": 0.6, "rules": [{"rule": "B", "share": 0.2}]}, base),    # a base-plan rule
                   ({"uniform_share": 0.5, "rules": [{"rule": "R", "share": 0.2}]}, base),    # does not sum to 1
                   ({"uniform_share": 0.6, "rules": [{"rule": "X", "share": 0.2}]}, base),    # unknown
                   ({"uniform_share": 0.2, "rules": [{"rule": "R", "share": 0.2}]}, {"B": 0.6}),  # uniform < 30%
                   ({"uniform_share": 0.5, "rules": [{"rule": "R", "share": 0.2}, {"rule": "Q", "share": 0.3}]}, {})):
        with pytest.raises(T.Rejected):
            T.check_allocation(bad, new, b, TH)
    with pytest.raises(T.Rejected):  # new rules together above 40%, even with a piloted one
        T.check_allocation({"uniform_share": 0.45, "rules": [{"rule": "R", "share": 0.35}, {"rule": "Q", "share": 0.2}]},
                           new, {}, TH, {"R"})
    assert T.base_allocation({"B": 0.2}, "r")["uniform_share"] == pytest.approx(0.8)


def test_metric_on(con_confirm):
    m = T.metric_on(con_confirm, "kind = 'SPLIT'", "top1")
    assert m["decisions"] > 100 and 0.5 < m["value"] <= 1
    r = T.metric_on(con_confirm, "kind = 'CITE'", "rank")
    assert r["value"] > 1


def test_weakness_rank(con_confirm):
    card = T.check_weakness(con_confirm, {"name": "W", "where_sql": "kind = 'CITE' and origin = 'NAMED'",
                                          "metric": "rank", "explanation": "test"}, TH)
    assert card["confirm"]["gap"] > TH.min_gap_rank and card["confirm_rank"]["slice"] > card["confirm_rank"]["comparison"]


# The checks after a round

M1_DIAG = common.RUNS / "haiku_s0" / "round1" / "eval" / "diag.parquet"
CITE0 = "kind = 'CITE' and origin = 'NAMED' and n_cite >= 20000"


def test_paired_effect_identity():
    e = T.paired_effect(str(DIAG), str(DIAG), "kind = 'CITE' and origin = 'NAMED'")
    assert e["effect"] == 0 and e["ci95"] == [0, 0] and e["target"]["decisions"] > 100
    assert "kind in ('CITE')" in e["comparison_sql"]
    s = T.slice_change(str(DIAG), str(DIAG), "kind = 'INST'")
    assert s["change"] == 0 and s["decisions"] > 100
    none = T.paired_effect(str(DIAG), str(DIAG), "kind = 'NOPE'")
    assert none["effect"] is None and T.verdict_new(none, None, False, TH)[0] == "unclear"


@pytest.mark.skipif(not M1_DIAG.exists(), reason="needs runs/haiku_s0")
def test_paired_effect_reproduces_the_doc():
    """From the design of the checks: round 0's rule, M0 -> M1, -1.36 [-1.75, -0.98]; NAMED INST -0.04."""
    e = T.paired_effect(str(DIAG), str(M1_DIAG), CITE0)
    assert round(e["effect"], 2) == -1.36 and e["ci95"][1] < -0.8 and e["target"]["decisions"] == 282
    assert T.verdict_new(e, None, False, TH)[0] == "effective"
    inst = T.paired_effect(str(DIAG), str(M1_DIAG), "kind = 'INST' and origin = 'NAMED'")
    assert round(inst["effect"], 2) == -0.04 and T.verdict_new(inst, None, False, TH)[0] == "unclear"
    m2 = common.RUNS / "haiku_s0" / "round2" / "eval" / "diag.parquet"
    if m2.exists():  # the uniform round 2 lost it: a confirmed rule would be "regressed"
        assert T.verdict_confirmed(T.paired_effect(str(M1_DIAG), str(m2), CITE0), None, TH)[0] == "regressed"


def test_verdicts():
    eff = lambda x, lo, hi: {"effect": x, "ci95": [lo, hi]}
    guard_bad = {"change": 0.5, "ci95": [0.2, 0.8]}
    assert T.verdict_new(eff(-0.5, -0.8, -0.2), None, False, TH)[0] == "effective"
    assert T.verdict_new(eff(-0.2, -0.3, -0.1), None, False, TH)[0] == "unclear"   # clear but too small
    assert T.verdict_new(eff(-0.5, -1.0, 0.1), None, False, TH)[0] == "unclear"    # large but not clear
    assert T.verdict_new(eff(0.4, 0.1, 0.7), None, False, TH)[0] == "harmful"
    assert T.verdict_new(eff(-0.5, -0.8, -0.2), guard_bad, False, TH)[0] == "harmful_guard"
    assert T.verdict_new(eff(-0.5, -0.8, -0.2), None, True, TH)[0] == "harmful"
    assert T.verdict_confirmed(eff(0.5, 0.2, 0.8), None, TH)[0] == "regressed"
    assert T.verdict_confirmed(eff(0.2, -0.1, 0.5), None, TH)[0] == "held"
    #: in the prediction's metric; top1 is better when higher
    top = lambda x, lo, hi: {"effect": x, "ci95": [lo, hi], "metric": "top1"}
    assert T.verdict_new(top(0.05, 0.02, 0.08), None, False, TH)[0] == "effective"
    assert T.verdict_new(top(-0.05, -0.08, -0.02), None, False, TH)[0] == "harmful"
    assert T.verdict_new(top(0.02, 0.01, 0.03), None, False, TH)[0] == "unclear"      # below 0.03
    assert T.verdict_new(eff(-0.5, -0.8, -0.2), {"change": -0.05, "ci95": [-0.08, -0.02], "metric": "top10"},
                         False, TH)[0] == "harmful_guard"
    assert T.verdict_new(eff(-0.5, -0.8, -0.2), {"change": 0.05, "ci95": [0.02, 0.08], "metric": "top10"},
                         False, TH)[0] == "effective"                                    # a top10 guard that rose
    assert T.verdict_new(eff(-0.5, -0.8, -0.2), None, False, TH, "kind harm")[0] == "harmful_guard"
    assert T.verdict_confirmed(top(-0.05, -0.08, -0.02), None, TH)[0] == "regressed"
    kn = {"effect": -0.2, "ci95": [-0.3, -0.12], "metric": "kind_nll"}
    assert T.verdict_new(kn, None, False, TH)[0] == "effective"


def test_neutral_fraction():
    n = np.array([[3, 2, 5], [4, 0, 1]], dtype=float)
    assert np.allclose(T.neutral_fraction(n, None), 1)
    assert np.allclose(T.neutral_fraction(n, {"INST": 2, "SPLIT": 2, "CITE": 2}), 1)
    assert np.allclose(T.neutral_fraction(n, {"INST": 0, "SPLIT": 0, "CITE": 1}), 0)
    assert np.allclose(T.neutral_fraction(n, {"INST": 1, "SPLIT": 1, "CITE": 4}), [[1, 1, 0.25], [1, 1, 0.25]])
    # the second claim has no SPLIT: leaving SPLIT out does not change its mix
    assert np.allclose(T.neutral_fraction(n, {"INST": 1, "SPLIT": 0, "CITE": 1}), [[0, 0, 0], [1, 0, 1]])


def test_inkind_loss():
    """kindloss patch: with full = 0 the loss of a decision ignores the logits of other kinds' moves."""
    import torch
    from types import SimpleNamespace
    from aifol.model.policy import loss_and_ranks
    # decision 0 is an INST (2 INST, 1 SPLIT, 2 CITE candidates), decision 1 a CITE (1 INST, 2 CITE)
    b = SimpleNamespace(size=2, inst_dec=np.array([0, 0, 1]), split_dec=np.array([0]), cite_dec=np.array([0, 0, 1, 1]),
                        target=np.array([0, 6]), log_weight=np.zeros(8, dtype=np.float32), kind=np.array([1, 2]))
    z = torch.tensor([1.0, 0.5, 0.2, 0.3, -1.0, 0.0, 0.7, 0.1])
    shift = torch.tensor([0, 0, 0, 0, 3.0, 3.0, 0, 0])  # decision 0's CITE candidates get much more likely
    full = lambda f: loss_and_ranks(z, b, full=np.array(f))[0].item()
    moved = lambda f: loss_and_ranks(z + shift, b, full=np.array(f))[0].item()
    assert full([1, 1]) == pytest.approx(loss_and_ranks(z, b)[0].item())
    assert moved([0, 1]) == pytest.approx(full([0, 1]))        # in-kind: decision 0 does not see its CITEs
    assert moved([1, 1]) > full([1, 1]) + 0.5                  # full loss: it does
    # flat order: INST 0, 1 (decision 0), 2 (decision 1); SPLIT 3 (0); CITE 4, 5 (0), 6, 7 (1)
    inkind0 = -torch.log_softmax(torch.tensor([1.0, 0.5]), 0)[0].item()
    full0 = -torch.log_softmax(z[[0, 1, 3, 4, 5]], 0)[0].item()
    full1 = -torch.log_softmax(z[[2, 6, 7]], 0)[1].item()
    assert full([0, 1]) == pytest.approx((inkind0 + full1) / 2)
    assert full([1, 1]) == pytest.approx((full0 + full1) / 2)
    assert full([0.5, 1]) == pytest.approx((0.5 * full0 + 0.5 * inkind0 + full1) / 2)


def test_trainer_reads_full_frac():
    """kindloss patch: the trainer reads f_inst/f_split/f_cite and gives every training row its share."""
    from types import SimpleNamespace
    from aifol.train.supervised import apply_weights, read_weights
    f = OUT / "ff.tsv"
    f.write_text("part\tclaim\tweight\tm_inst\tm_split\tm_cite\tf_inst\tf_split\tf_cite\n"
                 "P\ta\t1\t0\t0\t1\t1\t1\t0.25\nP\tb\t1\t1\t1\t1\t1\t1\t1\n", encoding="utf-8")
    w = read_weights(f)
    assert w.full_frac["P"]["a"] == {1: 1.0, 2: 0.25, 4: 1.0}
    part = SimpleNamespace(rows={"train": (np.arange(1, 6), None, None)}, claim=np.array([0, 0, 0, 0, 1, 1]),
                           claim_names=["a", "b"], move=np.array([2, 1, 1, 2, 4, 2], dtype=np.int8))
    apply_weights(part, w["P"], w.kind_mult["P"], w.full_frac["P"])
    assert part.full_frac == pytest.approx([1, 1, 1, 0.25, 1, 1])   # row 0 is not a train row
    apply_weights(part, w["P"], w.kind_mult["P"])
    assert part.full_frac is None


@pytest.mark.skipif(not (common.RUNS / "v2_opus_s0" / "round1" / "eval" / "diag.parquet").exists(),
                    reason="needs runs/v2_opus_s0")
def test_kind_check_finds_round1():
    """v2_opus_s0 round 0 -> 1 harmed NAMED INST and SPLIT (the model chose CITE), not helpers."""
    d0 = str(common.RUNS / "v2_opus_s0" / "round0" / "eval" / "diag.parquet")
    d1 = str(common.RUNS / "v2_opus_s0" / "round1" / "eval" / "diag.parquet")
    kc = T.kind_check(d0, d1, TH)
    harmed = {(c["origin"], c["kind"]) for c in kc["cells"] if c["harmed"]}
    assert harmed == {("NAMED", "INST"), ("NAMED", "SPLIT")} and kc["harmed_origins"] == ["NAMED"]
    assert T.kind_check(d0, d0, TH)["harmed"] == []
    split = T.paired_effect(d0, d1, "kind = 'SPLIT' and origin = 'NAMED'", metric="top1")
    assert split["metric"] == "top1" and split["effect"] < -0.03 and T.worse(split, "top1")[0] > 0.03
    assert "| YES" in T.kind_check_text(kc, "test")
    card_cite = {"kind_weights": {"INST": 0, "SPLIT": 0, "CITE": 1},
                 "pool": {"draws_by_kind": {"CITE": 1.0}, "named_draws_by_kind": {"CITE": 1.0}}}
    card_all = {"kind_weights": None, "pool": {"full_loss_share": 1.0, "draws_by_kind": {"INST": 0.5, "CITE": 0.5},
                                               "named_draws_by_kind": {"INST": 0.5, "CITE": 0.5}}}
    assert not T.rule_reaches(card_cite, "NAMED") and T.rule_reaches(card_all, "NAMED")
    assert not T.rule_reaches(card_all, "helper")


def test_repair_weights(con_pool):
    """the repair share is uniform sampling inside one origin, all of it with the full loss."""
    rules = {"R": {"weight_sql": "case when origin = 'NAMED' then 1.0 else 0.0 end",
                   "kind_weights": {"INST": 0, "SPLIT": 0, "CITE": 1}}}
    plain = R.write_weights(OUT / "r0.tsv.gz", con_pool, {"uniform_share": 0.8, "rules": {"R": 0.2}}, rules)
    rep = R.write_weights(OUT / "r1.tsv.gz", con_pool, {"uniform_share": 0.7, "rules": {"R": 0.2},
                                                       "repair": {"NAMED": 0.1}}, rules)
    named = lambda i: sum(i["named_draws_by_kind"].values())
    u = named(R.write_weights(OUT / "r2.tsv.gz", con_pool, {"uniform_share": 1.0, "rules": {}}, {}))
    assert named(rep) - named(plain) == pytest.approx(0.1 - 0.1 * u, abs=1e-3)
    assert rep["named_full_loss_share"] > plain["named_full_loss_share"]
    assert rep["repair"] == {"NAMED": 0.1}


def test_carry_over():
    card = {"weight_sql": "1", "prediction": {"slice_sql": "true"}}
    rule = lambda **kw: {"card": card, "share": 0.2, "status": "trial", "since": 0, "unclear_streak": 0, **kw}
    rules = {"eff": rule(), "unc1": rule(), "unc2": rule(unclear_streak=1), "unc3": rule(share=0.1, unclear_streak=2),
             "harm": rule(), "guard": rule(),
             "held1": rule(status="confirmed", held_streak=0, confirmed_share=0.2),
             "held2": rule(status="confirmed", held_streak=1, confirmed_share=0.2),
             "regr": rule(status="confirmed", share=0.1, held_streak=0, confirmed_share=0.2)}
    v = {"eff": "effective", "unc1": "unclear", "unc2": "unclear", "unc3": "unclear", "harm": "harmful",
         "guard": "harmful_guard", "held1": "held", "held2": "held", "regr": "regressed"}
    th = T.Thresholds(max_rules_total=10)  # no scaling here
    out, notes = T.carry_over(rules, {k: {"verdict": x} for k, x in v.items()}, 3, "d.parquet", th)
    assert out["eff"]["status"] == "confirmed" and out["eff"]["confirmed_diag"] == "d.parquet" and out["eff"]["share"] == 0.2
    assert out["unc1"]["share"] == 0.2 and out["unc2"]["share"] == 0.1 and "unc3" not in out
    assert "harm" not in out and out["guard"]["share"] == 0.1
    assert out["held1"]["share"] == 0.2 and out["held2"]["share"] == 0.1 and out["regr"]["share"] == 0.2
    assert len(notes) == len(rules)
    scaled, notes = T.carry_over({"a": rule(share=0.5), "b": rule(share=0.5)}, {}, 1, "d", TH)
    assert sum(r["share"] for r in scaled.values()) == pytest.approx(TH.max_rules_total) and "scaled" in notes[-1]


# run_round's own queries

def test_overview():
    for half in (0, 1, None):
        o = R.overview(DIAG, half)
        assert {r["kind"] for r in o["by_kind"]} == {"CITE", "INST", "SPLIT"}
        assert o["score"] > 0 and o["claims"] > 100 and o["claims_named"] > 10
    assert R.table_text(R.overview(DIAG, 0)["by_kind"]).startswith("kind | n")


def test_show_examples():
    con = db.connect()
    db.run(con, f"create table diag as {T.diag_view(str(DIAG), 0)}")
    text = R.show_examples(con, "kind = 'CITE' and lemma_cites_all <= 2", 2)
    assert "human move: CITE" in text and "the model ranked the human move" in text
    assert R.show_examples(con, "claim = 'x'", 2).startswith("ERROR")
    assert R.show_examples(con, "kind = 'NOPE'", 2) == "no decision matches"
    assert R.origin_of(con, *db.one(con, "select part, claim from diag limit 1"))


def test_confidence_carry_over():
    """A trial rule given high confidence: one more round at the full share when checks are unclear; no
    protection against harm; none once the record has lost it."""
    card = {"weight_sql": "1", "prediction": {"slice_sql": "true"}, "confidence": 0.8}
    rule = lambda streak, c=card: {"card": c, "share": 0.2, "status": "trial", "since": 0, "unclear_streak": streak}
    th = TH
    run = lambda r, v, prot=True: T.carry_over({"R": r}, {"R": {"verdict": v}}, 1, "d", th, prot)[0].get("R")
    assert run(rule(0), "unclear")["share"] == 0.2           # 1st unclear: kept, as for any rule
    assert run(rule(1), "unclear")["share"] == 0.2           # 2nd: still the full share (others are halved)
    assert run(rule(2), "unclear")["share"] == 0.1           # 3rd: halved
    assert run(rule(3), "unclear") is None                   # 4th: dropped
    assert run(rule(0), "harmful") is None                   # nothing protects against harm
    assert run(rule(1), "unclear", prot=False)["share"] == 0.1  # the record lost the protection
    low = dict(card, confidence=0.5)
    assert run(rule(1, low), "unclear")["share"] == 0.1
    assert T.confident(card, th, True) and not T.confident(card, th, False) and not T.confident({"confidence": None}, th, True)


def test_calibration():
    rec = lambda c, e: {"rule": "R", "round": 1, "confidence": c, "effective": e}
    good = T.calibration([rec(0.8, True), rec(0.9, True), rec(0.75, False), rec(0.3, False)], TH)
    assert good["protection"] and good["high_confidence"] == {"rules": 3, "effective": 2}
    assert good["brier"] == pytest.approx(((0.2) ** 2 + 0.1 ** 2 + 0.75 ** 2 + 0.3 ** 2) / 4)
    bad = T.calibration([rec(0.8, False), rec(0.9, False), rec(0.75, True)], TH)
    assert not bad["protection"] and "OFF" in T.calibration_text(bad, TH)
    assert T.calibration([rec(0.9, False), rec(0.9, False)], TH)["protection"]  # too few to judge yet
    assert T.calibration([rec(None, False)], TH)["rules"] == 0 and "no rule" in T.calibration_text(None, TH)
    checks = {"round": 2, "checks": {"R": {"verdict": "effective", "confidence": 0.8, "first_check": True},
                                     "S": {"verdict": "unclear", "confidence": 0.9, "first_check": False}}}
    assert R.first_check_records([checks]) == [{"rule": "R", "round": 2, "confidence": 0.8, "verdict": "effective",
                                                "effective": True}]


def test_pilot_harm():
    harm = {"paired": {"target": {"change": 0.5, "ci95": [0.2, 0.8]}}}
    assert T.pilot_harm(harm, TH) and not T.pilot_harm(None, TH)
    assert not T.pilot_harm({"paired": {"target": {"change": -0.5, "ci95": [-0.8, -0.2]}}}, TH)
    assert T.pilot_harm({"paired": {"target": {"change": 0.0, "ci95": [-0.1, 0.1]},
                                    "guard": {"change": 0.4, "ci95": [0.1, 0.7]}}}, TH)


def test_rule_kind_weights(con_pool):
    weak = {"W": {"name": "W"}}
    KW = T.Thresholds(allow_kind_weights=True)  # run_round --kind-weights on
    pred = {"slice_sql": "kind = 'CITE' and origin = 'NAMED'", "metric": "rank", "at_least": 0.3,
            "guard": {"slice_sql": "kind = 'INST'", "metric": "rank", "max_drop": 0.2}}
    card = T.check_rule(con_pool, {"name": "R", "weakness": "W", "hypothesis": "t", "prediction": pred,
                                   "weight_sql": "case when origin = 'NAMED' then 1.0 else 0.0 end",
                                   "kind_weights": {"INST": 0, "SPLIT": 0, "CITE": 1}}, weak, KW)
    assert card["pool"]["draws_by_kind"]["CITE"] == 1.0 and card["pool"]["named_draws_by_kind"]["CITE"] == 1.0
    assert card["confidence"] is None  # older submissions have none
    sure = T.check_rule(con_pool, {"name": "R", "weakness": "W", "hypothesis": "t", "prediction": pred,
                                   "weight_sql": "1.0", "kind_weights": {"INST": 0, "SPLIT": 0, "CITE": 1},
                                   "confidence": 0.75}, weak, KW)
    assert sure["confidence"] == 0.75
    with pytest.raises(T.Rejected):
        T.check_rule(con_pool, {"name": "R", "weakness": "W", "weight_sql": "1.0", "prediction": pred,
                                "kind_weights": {"INST": 0, "SPLIT": 0, "CITE": 1}, "confidence": 1.5}, weak, KW)
    anywhere = T.check_rule(con_pool, {"name": "R", "weakness": "W", "hypothesis": "t", "prediction": pred,
                                       "weight_sql": "1.0", "kind_weights": {"INST": 0, "SPLIT": 0, "CITE": 1}}, weak, KW)
    assert anywhere["kind_weights"]  # equal claim weights but kind multipliers: not uniform sampling
    for kw in ({"INST": 0, "SPLIT": 0, "CITE": 0}, {"INST": -1, "SPLIT": 1, "CITE": 1}):
        with pytest.raises(T.Rejected):
            T.check_rule(con_pool, {"name": "R", "weakness": "W", "weight_sql": "1.0", "kind_weights": kw,
                                    "prediction": pred}, weak, KW)
    with pytest.raises(T.Rejected):  # equal multipliers are uniform sampling again
        T.check_rule(con_pool, {"name": "R", "weakness": "W", "weight_sql": "1.0",
                                "kind_weights": {"INST": 2, "SPLIT": 2, "CITE": 2}, "prediction": pred}, weak, KW)


def test_kind_weights_off_by_default(con_pool):
    """a line refuses kind_weights unless run with --kind-weights on, and the agent's tool and
    prompt then do not offer them."""
    import agent_core as AC
    weak = {"W": {"name": "W"}}
    pred = {"slice_sql": "kind = 'CITE' and origin = 'NAMED'", "metric": "rank", "at_least": 0.3}
    sub = {"name": "R", "weakness": "W", "hypothesis": "t", "prediction": pred,
           "weight_sql": "case when origin = 'NAMED' then 1.0 else 0.0 end"}
    assert not TH.allow_kind_weights
    with pytest.raises(T.Rejected, match="switched off"):
        T.check_rule(con_pool, {**sub, "kind_weights": {"INST": 0, "SPLIT": 0, "CITE": 1}}, weak, TH)
    same = T.check_rule(con_pool, {**sub, "kind_weights": {"INST": 2, "SPLIT": 2, "CITE": 2}}, weak, TH)
    assert same["kind_weights"] is None  # equal multipliers are no kind weights
    assert T.check_rule(con_pool, sub, weak, TH)["pool"]["full_loss_share"] == 1.0
    props = lambda tools: next(t for t in tools if t["name"] == "submit_rule")["input_schema"]["properties"]
    assert "kind_weights" not in props(T.tools_b(False)) and "kind_weights" in props(T.tools_b(False, True))
    assert "kind_weights" in T.SUBMIT_RULE["input_schema"]["properties"]  # the shared constant is untouched
    fmt = dict(glossary="", max_calls=1, min_claims=1, max_share=0.1, smoke_steps=1, vram=1, slowdown=1, max_new=1,
               max_overlap=0.1, max_new_share=0.1, pilot_text="", effect_min=0.3, effect_min_top=0.03,
               effect_min_kind=0.1, kind_top1=0.02, kind_nll=0.1, repair=0.1, conf_min=0.7, calib_n=3, calib_rate=0.5)
    off = AC.STAGE_B.format(**fmt, kind_weights_text=AC.KIND_WEIGHTS_OFF)
    on = AC.STAGE_B.format(**fmt, kind_weights_text=AC.KIND_WEIGHTS_ON)
    assert "switched off" in off and "kind_weights (optional)" not in off and "kind_weights (optional)" in on


def test_write_weights_kind(con_pool):
    """The file's weights and multipliers give every kind exactly the mixture's share of the draws."""
    rules = {"R": {"weight_sql": "case when origin = 'NAMED' then 1.0 else 0.0 end",
                   "kind_weights": {"INST": 0, "SPLIT": 0, "CITE": 1}}}
    info = R.write_weights(OUT / "wk.tsv.gz", con_pool, {"uniform_share": 0.6, "rules": {"R": 0.4}}, rules)
    with gzip.open(OUT / "wk.tsv.gz", "rt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert lines[0] == "part\tclaim\tweight\tm_inst\tm_split\tm_cite\tf_inst\tf_split\tf_cite" and info["kind_multipliers"]
    a = np.array([[float(x) for x in ln.split("\t")[2:]] for ln in lines[1:]])
    n = np.array(db.rows(con_pool, "select n_inst, n_split, n_cite, usable from pool order by part, claim"), dtype=float)
    p_claim = a[:, 0] / a[:, 0].sum()
    m = a[:, 1:4]
    within = n[:, :3] * m / (n[:, :3] * m).sum(1, keepdims=True)  # what the trainer does in a claim
    kinds = (p_claim[:, None] * within).sum(0)
    uniform_cite = float((n[:, 2] / n[:, 3]).mean())
    assert kinds[2] == pytest.approx(0.6 * uniform_cite + 0.4, abs=1e-4)
    assert kinds == pytest.approx([info["draws_by_kind"][k] for k in T.KINDS], abs=1e-3)
    # kindloss patch: the CITE-only draws are trained in-kind, the uniform ones with the full loss
    f = a[:, 4:7]
    named = np.array([r[0] for r in db.rows(con_pool, "select origin = 'NAMED' from pool order by part, claim")])
    cite = (n[:, 2] > 0) & (n[:, 0] + n[:, 1] > 0)  # a proof of CITEs only keeps its mix: full loss there
    assert np.allclose(f[:, 0], 1) and np.allclose(f[:, 1], 1)           # INST and SPLIT: only uniform draws
    assert np.allclose(f[~named, 2], 1) and (f[named & cite, 2] < 0.5).all()  # NAMED CITE: mostly the rule's
    full = (p_claim[:, None] * within * f).sum()
    assert full == pytest.approx(info["full_loss_share"], abs=1e-3)
    assert 0.6 <= full < 0.62  # uniform's 0.6, plus the rule's draws from proofs that cite and do nothing else
    plain = R.write_weights(OUT / "wp.tsv.gz", con_pool, {"uniform_share": 1.0, "rules": {}}, {})
    assert not plain["kind_multipliers"]


def test_sampler_kind_patch():
    """The patched ai-fol trainer draws rows by the multipliers (loop/patch_aifol.py, "kind patch")."""
    from types import SimpleNamespace
    from aifol.train.supervised import apply_weights, read_weights
    from aifol.data.examples import Part
    part = SimpleNamespace(rows={"train": (np.arange(5), None, None)}, claim=np.array([0, 0, 0, 1, 1]),
                           claim_names=["a", "b"], move=np.array([1, 1, 2, 4, 2], dtype=np.int8))
    apply_weights(part, {"a": 1.0, "b": 1.0}, {"a": {1: 0.0, 2: 1.0, 4: 0.0}, "b": {1: 1.0, 2: 3.0, 4: 1.0}})
    assert part.row_weight == pytest.approx([0, 0, 0.5, 0.125, 0.375])
    rows = Part.sample(part, np.random.default_rng(0), 40000, "train")
    assert np.bincount(rows, minlength=5) / 40000 == pytest.approx([0, 0, 0.5, 0.125, 0.375], abs=0.01)
    apply_weights(part, {"a": 1.0, "b": 3.0})  # no multipliers: claims by weight, uniform inside, as before
    assert part.row_weight is None and part.claim_weight == pytest.approx([0.25, 0.75])
    f = OUT / "rw.tsv"
    f.write_text("part\tclaim\tweight\tm_inst\tm_split\tm_cite\nP\ta\t2\t0\t0\t3\n", encoding="utf-8")
    w = read_weights(f)
    assert w["P"]["a"] == 2.0 and w.kind_mult["P"]["a"] == {1: 0.0, 2: 3.0, 4: 0.0}
    f.write_text("part\tclaim\tweight\nP\ta\t2\n", encoding="utf-8")
    assert not read_weights(f).kind_mult


def test_stage_a_prev_rank():
    con = T.stage_a_db(str(DIAG), str(DIAG))
    assert db.scalar(con, "select count(*) from diag where prev_rank is distinct from rank") == 0
    assert db.scalar(T.stage_a_db(str(DIAG)), "select count(prev_rank) from diag") == 0


def test_slice_history():
    con = T.history_db([("round 0", str(DIAG)), ("again", str(DIAG))])
    text = T.slice_history(con, "kind = 'CITE' and origin = 'NAMED'")
    lines = text.splitlines()
    assert len(lines) == 3 and lines[1].split(" | ")[1:] == lines[2].split(" | ")[1:]
    assert T.slice_history(con, "claim = 'x'").startswith("ERROR")
    assert T.slice_history(con, "kind = 'NOPE'") == "no decision matches"


def test_overlap():
    con = db.connect()
    db.run(con, f"create table diag as {T.diag_view(str(DIAG), 0)}")
    assert T.overlap(con, "kind = 'CITE'", "kind = 'CITE' and origin = 'NAMED'") == 1.0
    assert T.overlap(con, "kind = 'CITE'", "kind = 'INST'") == 0.0


def test_plan_of_and_train_dir():
    old = {"round": 0, "allocation": {"uniform_share": 0.8, "rules": {"R": 0.2, "Z": 0.0}},
           "rules": {"R": {"weight_sql": "1", "prediction": {"slice_sql": "true"}}, "Z": {}},
           "train": {"reused": "runs/m0_v03_s0/model.pt"}}
    p = R.plan_of(old)
    assert set(p) == {"R"} and p["R"]["status"] == "trial" and p["R"]["share"] == 0.2
    assert R.plan_of({"plan": {"X": 1}}) == {"X": 1}
    assert R.train_dir_of(old, Path("runs/x")) == Path("runs/m0_v03_s0")
    assert R.train_dir_of({"round": 2, "run_dir": "runs/src"}, Path("runs/x")) == Path("runs/src/round2/train")
    assert R.train_dir_of({"round": 2, "train": {"dir": "d"}}, Path("runs/x")) == Path("d")


def test_draw_mix_and_log_stats():
    text = R.draw_mix([("m0", str(SAMPLES))])
    assert text.splitlines()[1].startswith("m0 | ") and text.count("%") == 6
    log = common.RUNS / "haiku_s0" / "round2" / "train"
    if (log / "log.jsonl").exists():
        s = R.train_log_stats(log)
        assert 1 < s["s_per_step"] < 5 and s["gpu_peak_gb"] > 1
    assert R.train_log_stats(OUT) == {}


def test_m0_schedule():
    """Round 0 must be the first steps of the run's one schedule."""
    ours = R.m0_schedule(M0 / "model.pt")  # trained on its own 2,000-step schedule: the haiku_s0 start
    assert (ours["steps"], ours["horizon"], ours["offset"]) == (2000, 2000, 0)
    theirs = common.RUNS / "m0_teammate_v03_s0" / "model.pt"  # Release checkpoints-1116, round0_v03_s0.pt
    if theirs.exists():
        t = R.m0_schedule(theirs)
        assert (t["steps"], t["horizon"], t["offset"]) == (2000, 18000, 0)


def test_smoke_verdict_catches_skipped_batches():
    """Replay sonnet_r2 (2026-11-17): every batch of a smoke test ran out of memory and it still passed."""
    d = OUT / "smoke_oom"
    d.mkdir(exist_ok=True)
    (d / "run.out").write_text("".join(f'{{"step": {s}, "skipped": "out of memory", "part": "P"}}\n'
                                       for s in range(1, 31)), encoding="utf-8")
    s = R.train_log_stats(d)
    assert s["oom_skipped"] == 30 and s["records"] == 0 and s["s_per_step"] is None
    base = {"s_per_step": 2.0}
    assert "ran out of GPU memory" in R.smoke_verdict({**s, "steps": 30}, base, TH)
    assert "no training step" in R.smoke_verdict({"records": 0, "oom_skipped": 0}, base, TH)
    ok = {"records": 3, "oom_skipped": 0, "gpu_peak_gb": 5.0, "s_per_step": 2.5}
    assert R.smoke_verdict(ok, base, TH) is None
    assert "GB" in R.smoke_verdict({**ok, "gpu_peak_gb": 30.0}, base, TH)
    assert "per step" in R.smoke_verdict({**ok, "s_per_step": 3.5}, base, TH)


def test_write_weights(con_pool):
    rules = {"R": {"weight_sql": "case when origin = 'NAMED' then 4.0 else 1.0 end"}}
    info = R.write_weights(OUT / "w.tsv.gz", con_pool, {"uniform_share": 0.5, "rules": {"R": 0.5}}, rules)
    with gzip.open(OUT / "w.tsv.gz", "rt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert lines[0] == "part\tclaim\tweight" and len(lines) - 1 == info["claims"]
    w = np.array([float(x.split("\t")[2]) for x in lines[1:]])
    assert abs(w.mean() - 1) < 1e-3 and info["max_weight"] > info["min_weight"] > 0


def test_pilot_sets():
    con = db.connect()
    db.run(con, f"create table diag as {T.diag_view(str(DIAG), 0)}")
    p = {"slice_sql": "kind = 'CITE' AND origin = 'NAMED'", "metric": "top1", "at_least": 0.03,
         "guard": {"slice_sql": "kind = 'INST' AND origin = 'NAMED'", "metric": "top1", "max_drop": 0.03}}
    sets, keep, n = R.pilot_sets(con, p, 12, 300)
    assert set(sets) == {"target", "rest", "guard"} and 0 < n <= 12
    m = R.pilot_measure(con, sets)
    assert 0 < m["target"]["decisions"] <= 300 and 0 < m["guard"]["decisions"] <= 300 and m["rest"]["decisions"] > 0
    t = db.arrow(con, f"select * from '{common.SAMPLES / 'diag.parquet'}' where {keep}")  # what evaluate.py reads
    assert t.num_rows >= max(x["decisions"] for x in m.values())
    del p["guard"]
    assert set(R.pilot_sets(con, p, 12, 300)[0]) == {"target", "rest"}
    with pytest.raises(ValueError):
        R.pilot_sets(con, {"slice_sql": "kind = 'NOPE'", "metric": "top1"}, 12, 300)


def test_ledger_roundtrip():
    f = OUT / "ledger.json"
    led = {"rounds": []}
    R.save_ledger(f, led, {"round": 0, "x": 1})
    R.save_ledger(f, led, {"round": 0, "x": 2})  # rewriting a round replaces it
    assert json.loads(f.read_text(encoding="utf-8")) == {"rounds": [{"round": 0, "x": 2}]}


# report_round and evaluate.py's sample loading

def test_report_draws(con_pool):
    R.write_weights(OUT / "w2.tsv.gz", con_pool, {"uniform_share": 1.0, "rules": {}}, {})
    rows = RR.draws(db.connect(), SAMPLES, OUT / "w2.tsv.gz")
    assert abs(sum(r["share"] for r in rows) - 1) < 1e-9 and "from_upweighted" in rows[0]
    assert RR.draws(db.connect(), SAMPLES, None)


def test_report_transcripts():
    for p in (common.RUNS / "gemini_a1" / "round0" / "stage_a.json", common.RUNS / "dryrun" / "round0" / "stage_b.json"):
        if p.exists():  # older transcripts lack the newer fields
            assert "call" in RR.transcript_md(p) or "`" in RR.transcript_md(p)


def test_evaluate_sample_query():
    con = db.connect()
    t = db.arrow(con, f"select * from '{common.SAMPLES / 'diag.parquet'}' where part = 'FOL' order by part, row")
    assert t.num_rows > 0 and "row" in t.column_names


def test_analyze_static_load():
    import analyze_static as A
    df = A.load(str(DIAG))
    assert len(df) == 12617 and df["kind"].notna().all()


def test_line_regression():
    """run_line stops a line whose model gets fewer decisions right than round 0's: the
    v2_opus_s0 numbers on the selection set (M0 -> M1) must trip the named limit, uniform-like gains must not."""
    import run_line as RL

    def sel(c, i, s, nc, ni, ns):
        return {"select": {"by_kind": [{"kind": "CITE", "n": 1083, "top1": c}, {"kind": "INST", "n": 4780, "top1": i},
                                       {"kind": "SPLIT", "n": 5410, "top1": s}],
                           "by_kind_named": [{"kind": "CITE", "n": 424, "top1": nc}, {"kind": "INST", "n": 1609, "top1": ni},
                                             {"kind": "SPLIT", "n": 1443, "top1": ns}]}}
    m0 = sel(0.099, 0.199, 0.970, 0.005, 0.079, 0.979)
    m1 = sel(0.146, 0.188, 0.955, 0.059, 0.048, 0.915)
    uniform_r2 = sel(0.203, 0.221, 0.976, 0.024, 0.086, 0.992)
    hr = RL.hit_rates(m0["select"])
    assert abs(hr["all"] - 0.559) < 0.001 and abs(hr["named"] - 0.444) < 0.001
    why = RL.regression(m1, m0, 0.01, 0.02)
    assert why and "named" in why and "all top1" not in why
    assert RL.regression(uniform_r2, m0, 0.01, 0.02) is None
    assert RL.regression({}, m0, 0.01, 0.02) is None


FAKE_EVAL = '''"""Stand-in for evaluate.py in test_eval_parallel_run: same arguments, writes the sample's rows under --where with
one made-up score column. With --fail-once-part P, the first shard that holds part P exits 1 (once)."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, sys.argv[sys.argv.index("--loop") + 1])
import db, pyarrow as pa, pyarrow.parquet as pq
ap = argparse.ArgumentParser()
for x in ("--ckpt", "--sample", "--out", "--where", "--batch", "--loop", "--fail-once-part", "--cuda-cache-gb", "--sleep"):
    ap.add_argument(x, default="")
ap.add_argument("--lemmas-of-sample", action="store_true")
a = ap.parse_args()
assert a.lemmas_of_sample and float(a.cuda_cache_gb) > 0
if a.sleep:
    import time; time.sleep(float(a.sleep))
mark = Path(a.out).parent / "failed_once"
if a.fail_once_part and f"'{a.fail_once_part}'" in a.where and not mark.exists():
    mark.write_text("x")
    sys.exit(1)
t = db.arrow(db.connect(), f"select part, row, half from '{a.sample}' where {a.where} order by part, row")
t = t.append_column("score", pa.array([float(r) * 0.5 + int(a.batch) for r in t["row"].to_pylist()]))
pq.write_table(t, a.out)
'''


def test_eval_parallel_plan_and_merge():
    """eval_parallel.py: every part lands in one shard, the shards are balanced, a shard's
    --where picks exactly its parts, and merging the shards in any order gives back evaluate.py's table."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import eval_parallel as EP
    con = db.connect()
    counts = db.rows(con, f"select part, count(*) from '{DIAG}' group by 1")
    plan = EP.plan_shards(counts, 6)
    parts = [p for s in plan for p in s["parts"]]
    assert sorted(parts) == sorted(p for p, _ in counts) and len(parts) == len(set(parts))
    sizes = [s["decisions"] for s in plan]
    assert sum(sizes) == 12617 and max(sizes) - min(sizes) <= max(n for _, n in counts)
    for s in plan:
        n = db.rows(con, f"select count(*) from '{common.SAMPLES / 'diag.parquet'}' "
                         f"where {EP.shard_where('', s['parts'])}")[0][0]
        assert n == s["decisions"]
    assert EP.shard_where("half = 1", ["A", "B'x"]) == "(half = 1) and part in ('A', 'B''x')"
    t = pq.read_table(DIAG)
    shards = [t.filter(pc.is_in(t["part"], pa.array(s["parts"]))) for s in plan]
    m = EP.merge(shards[::-1], t.num_rows)  # evaluate.py's order is (part, row)
    assert m.schema.equals(t.schema) and m.to_pandas().equals(t.to_pandas())  # pandas: NaN == NaN (Arrow: not)
    with pytest.raises(RuntimeError):
        EP.merge(shards[1:], t.num_rows)  # a shard missing
    with pytest.raises(RuntimeError):
        EP.merge(shards + shards[:1], t.num_rows + shards[0].num_rows)  # a shard twice
    a, b = shards[0], shards[1]
    a = a.set_column(a.schema.get_field_index("lemma"), "lemma", pa.nulls(a.num_rows))  # a shard with no CITE
    assert EP.merge([a, b], a.num_rows + b.num_rows).schema.field("lemma").type == pa.string()
    m = EP.machine()
    assert m["free_gb"] > 0 and m["commit_gb"] == m["commit_gb"]


def test_eval_parallel_run(out_dir):
    """eval_parallel.run with a stand-in scorer: the queue runs every shard, a failed shard is rerun alone and its
    log kept, the merge holds every decision once in (part, row) order, and the shard files are cleaned up."""
    import pyarrow.parquet as pq
    import eval_parallel as EP
    d = out_dir / "evalpar"
    d.mkdir(exist_ok=True)
    fake = d / "fake_eval.py"
    fake.write_text(FAKE_EVAL)
    sample = common.SAMPLES / "diag_fast.parquet"
    where = "half = 1"
    con = db.connect()
    first = db.rows(con, f"select min(part) from '{sample}' where {where}")[0][0]
    out = d / "diag.parquet"
    EP.run(Path("none.pt"), sample, out, where, procs=2, shards=4, batch=16, min_commit_gb=-1, kill_commit_gb=-1,
           stagger=0, poll=0.2, script=fake, script_args=("--loop", Path(__file__).resolve().parent,
                                                           "--fail-once-part", first))
    t = pq.read_table(out)
    want = db.arrow(con, f"select part, row, half from '{sample}' where {where} order by part, row")
    assert t.select(["part", "row", "half"]).equals(want)
    assert not list(d.glob("diag_shard*.parquet")) and not list(d.glob("diag_shard?.log"))
    stats = json.loads(out.with_suffix(".shards.json").read_text())
    assert stats["shards"] == 4 and stats["decisions"] == want.num_rows and stats["peak_running"] == 2
    failed = [s for s in stats["per_shard"] if len(s["tries"]) == 2]
    assert len(failed) == 1 and not failed[0]["tries"][0]["ok"] and failed[0]["tries"][1]["ok"]
    assert len(list(d.glob("diag_shard*.try1.log"))) == 1
    assert "===== shard 3" in out.with_suffix(".log").read_text()


def test_eval_parallel_stops_newest_when_memory_runs_low(out_dir, monkeypatch):
    """When commit headroom falls below kill_commit_gb with two shards running, the newest is stopped and queued
    again, and the rest run one at a time; the merge still holds every decision once."""
    import psutil
    import pyarrow.parquet as pq
    import eval_parallel as EP
    d = out_dir / "evalpar_low"
    d.mkdir(exist_ok=True)
    fake = d / "fake_eval.py"
    fake.write_text(FAKE_EVAL)
    sample = common.SAMPLES / "diag_fast.parquet"
    low = {"done": False}

    def machine():  # low headroom once, the first time two scorers are alive
        alive = []
        for c in psutil.Process().children(recursive=True):
            try:
                if "fake_eval" in " ".join(c.cmdline()):
                    alive.append(c)
            except psutil.Error:
                pass
        if len(alive) >= 2 and not low["done"]:
            low["done"] = True
            return {"free_gb": 10.0, "commit_gb": 1.0}
        return {"free_gb": 10.0, "commit_gb": 10.0}

    monkeypatch.setattr(EP, "machine", machine)
    out = d / "diag.parquet"
    EP.run(Path("none.pt"), sample, out, "half = 1", procs=2, shards=4, min_commit_gb=5, kill_commit_gb=2,
           stagger=0, poll=0.2, script=fake, script_args=("--loop", Path(__file__).resolve().parent, "--sleep", 1.5))
    want = db.arrow(db.connect(), f"select part, row, half from '{sample}' where half = 1 order by part, row")
    assert pq.read_table(out).select(["part", "row", "half"]).equals(want)
    stats = json.loads(out.with_suffix(".shards.json").read_text())
    assert low["done"] and stats["limit_at_end"] == 1 and stats["peak_running"] == 2
    stopped = [s for s in stats["per_shard"] if len(s["tries"]) == 2]
    assert len(stopped) == 1 and stopped[0]["tries"][0]["why"].startswith("stopped: commit headroom")
    assert sum(len(s["tries"]) for s in stats["per_shard"]) == 5  # nothing else was stopped or rerun


def test_wait_for_hold(out_dir):
    """run_round waits while <run>/HOLD exists and goes on once it is deleted."""
    import threading
    import time
    run = out_dir / "holdrun"
    run.mkdir(exist_ok=True)
    R.wait_for_hold(run, poll=0.05)  # no HOLD: returns at once
    (run / "HOLD").write_text("")
    threading.Timer(0.3, (run / "HOLD").unlink).start()
    t = time.time()
    R.wait_for_hold(run, poll=0.05)
    assert 0.25 < time.time() - t < 5 and not (run / "HOLD").exists()


def test_evaluate_reads_only_the_rows_it_scores():
    """evaluate.read_decisions keeps the goals and history of the scored rows exactly as the trace
    has them, across a record batch boundary, and a Part loaded from its table gives the same goals and moves."""
    import evaluate as E
    from aifol.data.examples import Part
    name = "ZF.Bool"  # small, and its decisions are two record batches
    full = common.read_arrow(name, "decisions")
    n = full.num_rows
    assert n > 65537
    need = np.array([0, 7, 65535, 65536, n - 1, n, -1])  # n and -1 are not rows and are left out
    table, children, history = E.read_decisions(name, need)
    rows = [0, 7, 65535, 65536, n - 1]
    assert sorted(history) == rows
    assert np.array_equal(children, full["children"].to_numpy())
    for r in rows:
        assert np.array_equal(table["goal"][r].values.to_numpy(), full["goal"][r].values.to_numpy())
        assert np.array_equal(history[r], full["history"][r].values.to_numpy())
    assert len(table["goal"][1].values) == 0  # not asked for
    assert (table.schema.metadata or {}).get(b"aifol.trace") == full.schema.metadata[b"aifol.trace"]
    whole = Part(common.TRACES / name, max_width=1024, cache=common.CACHE)
    with E.decisions_from(table):
        lean = Part(common.TRACES / name, max_width=1024, cache=common.CACHE)
    for r in rows:
        assert np.array_equal(lean.goal(r), whole.goal(r))
    for c in ("claim", "move", "k", "v", "lemma", "nv"):
        assert np.array_equal(getattr(lean, c), getattr(whole, c))
    assert np.array_equal(lean.fixed_mask, whole.fixed_mask)
    E.release()


def test_evaluate_lemmas_once_scores_like_the_joint_plan():
    """evaluate.logits (lemmas embedded once per part) gives model(b)'s scores on a real batch,
    up to float noise, and the same ranks."""
    import torch
    import evaluate as E
    from aifol.data.examples import Part, build_batch
    from aifol.model.policy import Policy
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = Policy.load(str(M0 / "model.pt"), dev)
    part = Part(common.TRACES / "ZF.Bool", max_width=1024, cache=common.CACHE)
    rows = part.all_rows("test")[:8]
    num_fixed = model.encoder.num_fixed
    with torch.no_grad():
        joint = build_batch(part, rows, np.random.default_rng(0), num_fixed=num_fixed, all_lemmas=True, max_inst=1 << 30)
        want = model(joint).float()
        with E.batch_without_plan():
            lean = build_batch(part, rows, np.random.default_rng(0), num_fixed=num_fixed, all_lemmas=True, max_inst=1 << 30)
        assert (lean.goal_pos == -1).all() and lean.primitive_names == []
        got = E.logits(model, part, lean, E.lemma_table(model, part)).float()
    assert got.shape == want.shape
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-3), (got - want).abs().max().item()
    a, b = E.score_batch(model, joint, torch.device(dev), want), E.score_batch(model, lean, torch.device(dev), got)
    assert np.array_equal(a["rank"], b["rank"]) and np.array_equal(a["rank_in_kind"], b["rank_in_kind"])
    import aifol.data.examples as ex
    assert ex.subgraph.__name__ == "subgraph" and ex.compile_plan.__name__ == "compile_plan"  # put back
