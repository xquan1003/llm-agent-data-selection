"""Tests of the v5 loop's measurements: calibration, the overshoot guard, checks against a control slice.
Real tables (M0 and v4b round 1, the uniform reference); no GPU.

    python -m pytest loop/test_v5.py -q
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

import common
import v4 as V
import v5 as V5

M0 = str(common.RUNS / "v2_opus_s0" / "round0" / "eval" / "diag.parquet")
R1 = str(common.RUNS / "v4b_opus_s0" / "round1" / "eval" / "diag.parquet")
G = "(case when origin in ('NAMED', 'MEET', 'BETA', 'CLASS') then origin else 'OTHER' end)"


def test_calibration_matches_sql():
    c = V5.calibration(M0, None)
    x = duckdb.sql(f"select avg((kind='CITE')::int), avg(p_cite), avg(case when kind <> 'CITE' then (p_cite > 0.5)::int end) "
                   f"from '{M0}' where {G} = 'MEET'").fetchall()[0]
    assert c["MEET"]["share_CITE"] == pytest.approx(x[0]) and c["MEET"]["p_CITE"] == pytest.approx(x[1])
    assert c["MEET"]["cite_over_half"] == pytest.approx(x[2])
    assert c["all"]["decisions"] == duckdb.sql(f"select count(*) from '{M0}'").fetchall()[0][0]
    for g in ("MEET", "NAMED", "all"):  # M0 over-predicts CITE in every group
        assert c[g]["p_CITE"] > c[g]["share_CITE"] + 0.02
        assert sum(c[g][f"p_{k}"] for k in V5.KINDS) == pytest.approx(1, abs=1e-6)
    txt = V5.calibration_text([("m0", c), ("again", c)])
    assert "MEET" in txt and txt.count("\n") == 7


def card(kind: str, origin=None, adjust=False, **ranges) -> dict:
    cond = V.normalize_condition({"kind": kind, "origin": origin, **ranges}, origins={"MEET", "NAMED", "BETA"})
    return {"condition": cond, "adjust": adjust}


def test_overshoot(tmp_path):
    th = V5.V5Thresholds()
    # M0 under-predicts INST: no overshoot for a rule that favours INST, overshoot for one that disfavours it
    c = card("INST", ["MEET"])
    o = V5.overshoot(M0, c, 4.0, th)
    assert o["p_minus_share"] < -0.05 and not o["overshoot"]
    assert V5.overshoot(M0, c, 0.5, th)["overshoot"]
    assert V5.overshoot(M0, card("INST", adjust=True), 4.0, th) is None  # adjusted rules shift no prior
    # a table where INST is over-predicted
    df = duckdb.sql(f"select * from '{M0}'").df()
    df["p_inst"] = np.clip(df["p_inst"] + 0.2, 0, 1)
    f = str(tmp_path / "over.parquet")
    df.to_parquet(f)
    o = V5.overshoot(f, c, 4.0, th)
    assert o["overshoot"] and o["p_minus_share"] > 0.02
    # the state condition: goals with an INST move, old enough for k_from_end >= 3
    sql = V5._state_sql(card("INST", ["MEET"], k_from_end_min=3)["condition"])
    assert sql == "origin in ('MEET') and n_inst > 0 and goal_width >= 4"
    # apply_overshoot shrinks the rule and notes why
    base = {"focus": {"r": {"card": c, "mult": 4.0}}, "theorem": {}}
    notes = {"r": "kept: unclear, one more round"}
    out = V5.apply_overshoot(base, notes, f, th)
    assert out["r"]["overshoot"] and base["focus"]["r"]["mult"] == pytest.approx(2.0) and "overshoot" in notes["r"]


def test_controlled_effect_against_pandas():
    sl = "kind = 'INST' and coalesce(k_from_end >= 3, false)"
    ctl = V5.default_control(sl, "INST")
    eff = V5.vs_uniform_controlled(M0, R1, 1, sl, ctl, "kind_nll", boot=200)
    assert eff["controlled"] and eff["decisions"] > 100 and eff["control_decisions"] > 100
    kn = "-ln(greatest(case kind when 'INST' then p_inst when 'SPLIT' then p_split else p_cite end, 1e-12))"

    def load(f, name):
        return duckdb.sql(f"select part, row, {kn} as {name} from '{f}'").df()
    b = duckdb.sql(f"select part, row, kind, k_from_end, half, {kn} as b from '{M0}'").df()
    d = b.merge(load(R1, "a"), on=["part", "row"])
    us = V.uniform_tables(1)
    u0 = V.uniform_tables(0)
    for i, (x, y) in enumerate(zip(u0, us)):
        d = d.merge(load(x, f"ub{i}"), on=["part", "row"]).merge(load(y, f"ua{i}"), on=["part", "row"])
    d = d[d.half == 1]
    S = (d.kind == "INST") & (d.k_from_end >= 3)
    C = (d.kind == "INST") & ~S
    ours = (d.a - d.b)[S].mean() - (d.a - d.b)[C].mean()
    uni = np.mean([(d[f"ua{i}"] - d[f"ub{i}"])[S].mean() - (d[f"ua{i}"] - d[f"ub{i}"])[C].mean() for i in range(len(us))])
    assert eff["effect"] == pytest.approx(ours - uni, abs=1e-9)
    assert eff["improvement"] == pytest.approx(-(ours - uni), abs=1e-9)
    raw = (d.a - d.b)[S].mean() - np.mean([(d[f"ua{i}"] - d[f"ub{i}"])[S].mean() for i in range(len(us))])
    assert eff["uncontrolled_improvement"] == pytest.approx(-raw, abs=1e-9)
    lo, hi = eff["improvement_ci95"]
    assert lo < eff["improvement"] < hi
    v, why = V.verdict(eff, 0.2, V5.V5Thresholds())
    assert v in ("effective", "unclear", "harmful")


def test_uncontrolled_when_the_control_is_empty_equals_v4():
    sl = "kind = 'CITE' and origin = 'NAMED'"
    eff = V5.vs_uniform_controlled(M0, R1, 1, sl, "false", "rank", boot=200)
    old = V.vs_uniform(M0, R1, 1, sl, "rank", boot=200)
    assert not eff["controlled"] and "why_uncontrolled" in eff
    assert eff["effect"] == pytest.approx(old["effect"], abs=1e-9)
    assert eff["ci95"][0] == pytest.approx(old["ci95"][0], abs=0.05)


def test_default_control():
    assert V5.default_control("kind = 'CITE'", "CITE") == "kind = 'CITE' and not coalesce((kind = 'CITE'), false)"
    assert V5.default_control("origin = 'NAMED'", None) == "not coalesce((origin = 'NAMED'), false)"
