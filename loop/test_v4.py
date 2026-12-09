"""Tests of the v4 loop: the trainer's focus patch, the plan estimates, the checks against the uniform
reference, verdicts and carry-over. Real tables; one small part of the traces.

    python -m pytest loop/test_v4.py -q
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

import common  # noqa: F401  (sets up the ai-fol path)
import db
import v4 as V
from common import TABLES, TRACES

PART = "ZF-Induct.ListN"
M0 = str(common.RUNS / "v2_opus_s0" / "round0" / "eval" / "diag.parquet")


def origins_of(part: str) -> dict:
    con = db.connect()
    return {c: o for c, o in db.rows(con, f"select claim, origin from '{TABLES / 'claims.parquet'}' where part = ? "
                                          f"and agent_split = 'train' and outcome = 'ok'", [part])}


@pytest.fixture(scope="module")
def part():
    from aifol.data.examples import Part
    return Part(TRACES / PART, max_width=1024, cache=common.CACHE)


def test_condition_validation():
    with pytest.raises(V.Rejected):
        V.normalize_condition({"kind": "CITE", "k_from_end_min": 1})
    with pytest.raises(V.Rejected):
        V.normalize_condition({"kind": "INST", "lemma_cites_all_max": 5})
    with pytest.raises(V.Rejected):
        V.normalize_condition({})
    with pytest.raises(V.Rejected):
        V.normalize_condition({"origin": ["NOPE"]})
    c = V.normalize_condition({"k_from_end_min": 1})
    assert V.condition_sql(c) == "kind in ('INST', 'SPLIT') and coalesce(k_from_end >= 1, false)"
    c = V.normalize_condition({"kind": "CITE", "lemma_cites_all_max": 20, "origin": "NAMED"})
    assert V.condition_sql(c) == "origin in ('NAMED') and kind = 'CITE' and coalesce(lemma_cites_all <= 20, false)"
    assert V.is_state_only(V.normalize_condition({"origin": ["NAMED"], "goal_width_min": 100}))
    assert not V.is_state_only(V.normalize_condition({"kind": "SPLIT"}))


def focus_of(rules: list[dict]):
    from aifol.train.focus import Focus
    return Focus({"lemma_table": str(TABLES / "lemmas.parquet"), "rules": rules})


def test_trainer_rows_keep_claim_shares(part):
    from aifol.train.supervised import apply_weights
    org = origins_of(PART)
    w = {c: (3.0 if o == "NAMED" else 1.0) for c, o in org.items()}
    focus = focus_of([{"name": "s", "mult": 0.25, "kind": "SPLIT"}, {"name": "c", "mult": 4.0, "kind": "CITE"}])
    apply_weights(part, w, focus=focus, origins=org)
    r, first, count = part.rows["train"]
    _, inv = np.unique(part.claim[r], return_inverse=True)
    per_claim = np.bincount(inv, weights=part.row_weight)
    assert np.allclose(per_claim, part.claim_weight, atol=1e-12)
    # Inside a claim, a CITE row weighs 16 times a SPLIT row and 4 times an INST row.
    c = next(i for i in range(len(first)) if {1, 2, 4} <= set(part.move[r][inv == i].tolist()))
    rows = np.flatnonzero(inv == c)
    by = {mv: part.row_weight[rows][part.move[r][rows] == mv][0] for mv in (1, 2, 4)}
    assert by[2] / by[4] == pytest.approx(16.0) and by[2] / by[1] == pytest.approx(4.0)


def test_trainer_offsets_by_candidate(part):
    from aifol.data.examples import build_batch
    from aifol.train.supervised import apply_weights
    org = origins_of(PART)
    focus = focus_of([{"name": "s", "mult": 0.25, "kind": "SPLIT"}, {"name": "c", "mult": 4.0, "kind": "CITE"}])
    apply_weights(part, {c: 1.0 for c in org}, focus=focus, origins=org)
    rng = np.random.default_rng(0)
    rows = part.sample(rng, 16, "train")
    b = build_batch(part, rows, rng, num_fixed=1024)
    adj = focus.candidate_offsets(part, b, part.focus_origin)
    ni, ns = len(b.inst_dec), len(b.split_dec)
    assert len(adj) == ni + ns + len(b.cite_dec)
    assert np.allclose(adj[:ni], 0) and np.allclose(adj[ni:ni + ns], math.log(0.25)) and np.allclose(adj[ni + ns:], math.log(4))


def test_trainer_matches_sql_on_pool_decisions(part):
    """The trainer's condition test and condition_sql agree on every sampled decision of the part."""
    org = origins_of(PART)
    con = db.connect()
    rows = db.rows(con, f"select row, origin::varchar, kind::varchar, goal_width, k_from_end, lemma_cites_all, "
                        f"lemma_synthetic from '{V.POOL_DECISIONS}' where part = ? order by row", [PART])
    assert rows
    conds = [{"kind": "INST", "k_from_end_min": 1}, {"kind": "CITE", "lemma_cites_all_max": 30},
             {"lemma_synthetic": False}, {"origin": ["NAMED"], "kind": "SPLIT", "goal_width_min": 20},
             {"k_from_end_max": 0}]
    r = np.array([x[0] for x in rows])
    ob = np.array([org.get(n, "") for n in part.claim_names], dtype=object)
    for c in conds:
        cond = V.normalize_condition(c)  # what focus_json hands the trainer
        f = focus_of([{"name": "x", "mult": 2.0, **{k: cond[k] for k in V.FOCUS_KEYS}}])
        got = f.log_mult(PART, ob[part.claim[r]], np.diff(part.goal_offsets)[r], part.move[r], part.k[r],
                         part.lemma[r]) > 0
        db.run(con, "create or replace table t as select * from (values " + ", ".join(
            f"({x[0]}, '{x[1]}', '{x[2]}', {x[3]}, {'null' if x[4] is None else x[4]}, "
            f"{'null' if x[5] is None else x[5]}, {'null' if x[6] is None else str(x[6]).lower()})" for x in rows)
            + ") v(row, origin, kind, goal_width, k_from_end, lemma_cites_all, lemma_synthetic)")
        want = np.array([bool(x[0]) for x in db.rows(con, f"select coalesce(({V.condition_sql(cond)}), false) from t order by row")])
        assert (got == want).all(), c


def test_loss_with_adjustment():
    import torch
    from types import SimpleNamespace
    from aifol.model.policy import loss_and_ranks
    b = SimpleNamespace(inst_dec=np.array([0, 0, 1]), split_dec=np.array([0, 1]), cite_dec=np.array([0, 1, 1]),
                        target=np.array([3, 7]), log_weight=np.zeros(8, dtype=np.float32), kind=np.array([4, 2]),
                        size=2)
    b.size = 2
    logits = torch.tensor([0.5, -1.0, 2.0, 0.3, 1.0, 0.2, -0.5, 0.7])
    adj = np.array([0, 0, 0, np.log(0.25), np.log(0.25), np.log(4), np.log(4), np.log(4)], dtype=np.float32)
    loss, rank = loss_and_ranks(logits, b, weighted=True, adj=adj)
    z = logits + torch.tensor(adj)
    dec = [0, 0, 1, 0, 1, 0, 1, 1]
    want = []
    for d, t in ((0, 3), (1, 7)):
        idx = [i for i in range(8) if dec[i] == d]
        want.append(-(z[t] - torch.logsumexp(z[idx], 0)))
    assert float(loss) == pytest.approx(float(torch.stack(want).mean()), rel=1e-6)
    # ranks stay on the raw logits
    assert rank.tolist() == [1, 2]


def test_plan_mix_uniform_and_floors():
    con = V.pd_db()
    m = V.plan_mix(con, None, [])
    assert sum(m["by_kind"].values()) == pytest.approx(1.0)
    assert m["by_kind"]["SPLIT"] == pytest.approx(0.497, abs=0.01)
    c = V.normalize_condition({"kind": "SPLIT"})
    m2 = V.plan_mix(con, None, [(c, 0.25)])
    assert m2["by_kind"]["SPLIT"] < 0.25
    assert V.matched_share(con, None, [], c) == pytest.approx(m["by_kind"]["SPLIT"])


def test_vs_uniform_against_pandas():
    import pandas as pd
    u0, u1 = V.uniform_tables(0), V.uniform_tables(1)
    eff = V.vs_uniform(u0[0], u1[0], 1, "kind = 'CITE'", "nll")
    t = {i: (pd.read_parquet(a)[["part", "row", "nll", "kind", "half"]], pd.read_parquet(b)[["part", "row", "nll"]])
         for i, (a, b) in enumerate(zip(u0, u1))}
    base = t[0][0]
    base = base[(base.kind == "CITE") & (base.half == 1)][["part", "row"]]
    ds = []
    for i, (a, b) in t.items():
        m = base.merge(a, on=["part", "row"]).merge(b, on=["part", "row"], suffixes=("_0", "_1"))
        ds.append((m.nll_1 - m.nll_0).to_numpy())
    want = ds[0].mean() - np.mean([d.mean() for d in ds])
    assert eff["effect"] == pytest.approx(want, abs=1e-9)
    assert eff["improvement"] == pytest.approx(-want, abs=1e-9)


def test_score_vs_uniform_runs():
    s = V.score_vs_uniform(V.uniform_tables(0)[0], V.uniform_tables(1)[0], 1)
    assert s["uniform_seeds"] == 3 and s["score"] == pytest.approx(s["uniform_score_by_seed"][0])


def test_verdicts_and_carry_over():
    th = V.V4Thresholds()
    e = {"effect": -0.3, "metric": "rank", "improvement": 0.3, "improvement_ci95": [0.1, 0.5]}
    assert V.verdict(e, 0.2, th)[0] == "effective"
    assert V.verdict(dict(e, improvement_ci95=[-0.1, 0.7]), 0.2, th)[0] == "unclear"
    assert V.verdict(dict(e, improvement=-0.3, improvement_ci95=[-0.5, -0.1]), 0.2, th)[0] == "harmful"
    assert V.verdict(dict(e, improvement=-0.05, improvement_ci95=[-0.12, 0.02]), -0.1, th)[0] == "ok"
    assert V.verdict(dict(e, improvement=-0.3, improvement_ci95=[-0.4, -0.2]), -0.1, th)[0] == "harmful"
    card = {"condition": {"kind": "CITE"}, "condition_sql": "kind = 'CITE'"}
    plan = {"focus": {"a": {"card": card, "mult": 4.0, "status": "trial"}, "b": {"card": card, "mult": 3.0},
                      "c": {"card": card, "mult": 1.4, "unclear_streak": 1}},
            "theorem": {"t": {"card": {"weight_sql": "1"}, "share": 0.2}}}
    checks = {"a": {"verdict": "effective"}, "b": {"verdict": "harmful"}, "c": {"verdict": "unclear"},
              "t": {"verdict": "unclear"}}
    base, notes = V.carry_over(plan, checks, None, th, 2)
    assert set(base["focus"]) == {"a"} and base["focus"]["a"]["status"] == "confirmed"
    assert base["theorem"]["t"]["share"] == 0.2 and base["theorem"]["t"]["unclear_streak"] == 1
    bad = {"effect": 0.05, "ci95": [0.01, 0.09]}
    base, notes = V.carry_over(plan, {"a": {"verdict": "unclear"}, "t": {"verdict": "unclear"}}, bad, th, 2)
    assert base["focus"]["a"]["mult"] == pytest.approx(2.0) and base["theorem"]["t"]["share"] == pytest.approx(0.1)
    assert notes["overall_harm"]


def test_focus_json_roundtrip(tmp_path):
    from aifol.train.focus import Focus
    c = V.normalize_condition({"kind": "CITE", "lemma_cites_all_max": 10})
    p = V.focus_json({"x": {"card": {"condition": c}, "mult": 3.0}}, tmp_path / "f.json")
    f = Focus.read(p)
    assert len(f.rules) == 1 and f.rules[0]["lemma_cites_all"] == [None, 10.0] and f.lemmas


def test_unadjusted_rule_samples_but_adds_no_offset(part):
    from aifol.data.examples import build_batch
    from aifol.train.supervised import apply_weights
    org = origins_of(PART)
    focus = focus_of([{"name": "i", "mult": 3.0, "kind": "INST", "adjust": False},
                      {"name": "c", "mult": 2.0, "kind": "CITE"}])
    apply_weights(part, {c: 1.0 for c in org}, focus=focus, origins=org)
    r, first, _ = part.rows["train"]
    _, inv = np.unique(part.claim[r], return_inverse=True)
    c = next(i for i in range(len(first)) if {1, 2, 4} <= set(part.move[r][inv == i].tolist()))
    rows = np.flatnonzero(inv == c)
    by = {mv: part.row_weight[rows][part.move[r][rows] == mv][0] for mv in (1, 2, 4)}
    assert by[1] / by[4] == pytest.approx(3.0) and by[2] / by[4] == pytest.approx(2.0)
    rng = np.random.default_rng(1)
    b = build_batch(part, part.sample(rng, 16, "train"), rng, num_fixed=1024)
    adj = focus.candidate_offsets(part, b, part.focus_origin)
    ni, ns = len(b.inst_dec), len(b.split_dec)
    assert np.allclose(adj[:ni + ns], 0) and np.allclose(adj[ni + ns:], math.log(2))


def test_overall_harm_by_level_shrinks_confirmed_rules():
    th = V.V4Thresholds()
    level = {"effect": 0.19, "ci95": [-0.18, 0.57], "score": 2.27, "uniform_score_by_seed": [2.02, 2.01, 2.15],
             "score_minus_uniform_mean": 0.21}
    assert V.overall_harmed(level, th)
    assert not V.overall_harmed(dict(level, score=2.10, score_minus_uniform_mean=0.04), th)
    card = {"condition": {"kind": "CITE"}, "condition_sql": "kind = 'CITE'"}
    plan = {"focus": {"cite": {"card": card, "mult": 3.0, "status": "trial"}}, "theorem": {}}
    base, notes = V.carry_over(plan, {"cite": {"verdict": "effective"}}, level, th, 1)
    assert base["focus"]["cite"]["status"] == "confirmed" and base["focus"]["cite"]["mult"] == pytest.approx(3 ** 0.5)
    assert notes["overall_harm"]
