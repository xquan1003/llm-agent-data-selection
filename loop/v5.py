"""v5 of the agent loop: what changes against v4 (v4.py), and the new measurements.

Why a v5: every model of every line, ours and the teammate's uniform ones, gives CITE far more
probability at evaluation than CITE is right (mean p_cite 0.13-0.32 per origin group, where 6-16% of decisions are
CITEs), and the largest part of the score is INST kind_nll: INST decisions where the model is all but sure a lemma
should be cited. The cause is in training, not in the choice of decisions: a decision's loss sees 64 of a part's
38k-93k lemmas, the 32 with the most literal overlap and 31 random ones, and the lemmas the model scores highest at
INST goals are almost never among them, so the loss estimates the CITE block's log-partition 3-8 nats too low. v4b's
gain came from adjust=false rules that drew more INST decisions on older formulas, a hand correction of this bias,
which kept recurring and stopped paying after round 4.

What changes:
1. Training (trainer's mine patch, loop/aifol_mine.py): 24 of the 32 hard CITE negatives of every training decision
   are the lemmas the current model scores highest for its goal (MINED_NEGATIVES).
2. The uniform reference lines were trained without it, so a rule's slice changing more than the uniform lines' no
   longer says the rule did it. A rule is now checked against a control slice (its prediction's compare_sql; by
   default the same move kind outside the rule's slice): (our change on the slice minus our change on the control)
   minus (the same difference for the uniform lines), paired by decision (vs_uniform_controlled).
3. Calibration: per origin group, each move kind's share of the decisions next to the mean probability the model
   gives it (calibration). A rule with adjust = false that deliberately shifts a kind prior is made one step weaker
   by the script when the kind it favours is now predicted more often than it is right in the origins it covers
   (overshoot), the push-back v4b had no check for.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import db
import agent_tools as T
import v4 as V
from v4 import GROUP_SQL, GROUPS, KINDS

MINED_NEGATIVES = 24  # of the trainer's 32 hard CITE negatives (--mined-negatives)
TRAIN_EXTRA = ["--mined-negatives", str(MINED_NEGATIVES)]
P_COL = {"INST": "p_inst", "SPLIT": "p_split", "CITE": "p_cite"}


@dataclass
class V5Thresholds(V.V4Thresholds):
    overshoot_margin: float = 0.01   # mean p of the favoured kind above its share of the decisions by this much
    min_control_decisions: int = 100  # a control slice on the confirm half; fewer: the check is not controlled


# ---- calibration ---------------------------------------------------------------------------------------------

def calibration(table: str, half: int | None = 0) -> dict:
    """Per origin group and over all decisions: decisions, each move kind's share of them and the mean probability
    the model gives that kind, and the share of INST and SPLIT decisions where CITE gets more than half the mass.
    A calibrated model has the mean probability equal to the share."""
    cond = "" if half is None else f"where half = {half}"
    sel = ("count(*), avg((kind = 'INST')::int), avg(p_inst), avg((kind = 'SPLIT')::int), avg(p_split), "
           "avg((kind = 'CITE')::int), avg(p_cite), avg(case when kind <> 'CITE' then (p_cite > 0.5)::int end)")
    con = db.connect()
    rows = db.rows(con, f"select {GROUP_SQL} g, {sel} from '{table}' {cond} group by all")
    rows += db.rows(con, f"select 'all', {sel} from '{table}' {cond}")
    keys = ("decisions", "share_INST", "p_INST", "share_SPLIT", "p_SPLIT", "share_CITE", "p_CITE", "cite_over_half")
    return {r[0]: dict(zip(keys, r[1:])) for r in rows}


def calibration_text(columns: list[tuple[str, dict]]) -> str:
    """One row per origin group: the kinds' shares of the decisions, then per model the mean probabilities and the
    share of INST/SPLIT decisions with p_cite > 0.5."""
    head = ("origin group | decisions | share INST / SPLIT / CITE | " +
            " | ".join(f"{lab}: mean p INST / SPLIT / CITE | {lab}: INST+SPLIT with p_cite>0.5" for lab, _ in columns))
    lines = [head, "---|" * (3 + 2 * len(columns))]
    first = columns[0][1]
    for g in list(GROUPS) + ["all"]:
        if g not in first:
            continue
        v = first[g]
        row = [g, str(int(v["decisions"])), " / ".join(f"{v['share_' + k]:.3f}" for k in KINDS)]
        for _, c in columns:
            x = c.get(g)
            row.append("-" if x is None else " / ".join(f"{x['p_' + k]:.3f}" for k in KINDS))
            row.append("-" if x is None or x["cite_over_half"] is None else f"{x['cite_over_half'] * 100:.1f}%")
        lines.append(" | ".join(row))
    return "\n".join(lines)


def _state_sql(cond: dict) -> str:
    """The goals where a focus rule's moves can be candidates: its origins and goal_width range, at least one move of
    its kind, and a formula old enough for its k_from_end minimum."""
    parts = []
    if cond.get("origin"):
        parts.append("origin in (" + ", ".join("'" + o.replace("'", "''") + "'" for o in cond["origin"]) + ")")
    lo, hi = cond.get("goal_width") or [None, None]
    if lo is not None:
        parts.append(f"goal_width >= {lo:g}")
    if hi is not None:
        parts.append(f"goal_width <= {hi:g}")
    k = cond.get("kind")
    if k == "INST":
        parts.append("n_inst > 0")
    elif k == "SPLIT":
        parts.append("n_split > 0")
    klo = (cond.get("k_from_end") or [None, None])[0]
    if klo is not None:
        parts.append(f"goal_width >= {klo + 1:g}")
    return " and ".join(parts) or "true"


def overshoot(table: str, card: dict, mult: float, th: V5Thresholds, half: int | None = 1, boot: int = 1000,
              seed: int = 0) -> dict | None:
    """For a focus rule with adjust = false and a move kind: over the goals where its moves can be candidates
    (_state_sql), the mean probability the model gives that kind minus the kind's share of the decisions (confirm
    half), with a bootstrap over theorem groups. The rule overshoots when the kind it favours (mult > 1) is now
    predicted more often than it is right by more than th.overshoot_margin with the interval above 0 (or, for
    mult < 1, less often by that much)."""
    cond = card.get("condition") or {}
    k = cond.get("kind")
    if card.get("adjust", True) is not False or not k:
        return None
    where = _state_sql(cond)
    cnd = "" if half is None else f"and half = {half}"
    con = db.connect()
    rows = db.rows(con, f"select grp, count(*), sum({P_COL[k]} - (kind = '{k}')::int) from '{table}' "
                        f"where ({where}) {cnd} group by grp")
    if not rows:
        return {"state_sql": where, "kind": k, "decisions": 0, "overshoot": False}
    a = np.array([r[1:] for r in rows], dtype=float)
    n, s = a[:, 0], a[:, 1]
    diff = float(s.sum() / n.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), (boot, len(n)))
    bs = s[idx].sum(1) / n[idx].sum(1)
    lo, hi = float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
    if mult > 1:
        over = diff > th.overshoot_margin and lo > 0
    else:
        over = diff < -th.overshoot_margin and hi < 0
    return {"state_sql": where, "kind": k, "decisions": int(n.sum()), "p_minus_share": diff, "ci95": [lo, hi],
            "overshoot": bool(over)}


def apply_overshoot(base: dict, notes: dict, table: str, th: V5Thresholds) -> dict:
    """Make every adjust = false focus rule of the base plan that overshoots one step weaker (V.shrink), or drop it
    when too weak. Returns the measurements by rule."""
    out = {}
    for name, e in list(base.get("focus", {}).items()):
        o = overshoot(table, e["card"], float(e["mult"]), th)
        if o is None:
            continue
        out[name] = o
        if not o["overshoot"]:
            continue
        e2 = V.shrink(e, th)
        if e2 is None:
            base["focus"].pop(name)
            notes[name] = notes.get(name, "kept") + "; dropped: overshoot (its kind is now over-predicted)"
        else:
            base["focus"][name] = e2
            notes[name] = notes.get(name, "kept") + (f"; shrunk: overshoot, mean p_{o['kind']} exceeds the share of "
                                                     f"{o['kind']} decisions by {o['p_minus_share']:+.3f}")
    return out


# ---- checks against a control slice ---------------------------------------------------------------------------

def default_control(slice_sql: str, kind: str | None) -> str:
    """The same move kind outside the slice, or every decision outside it when the rule has no kind."""
    return f"kind = '{kind}' and not coalesce(({slice_sql}), false)" if kind else f"not coalesce(({slice_sql}), false)"


def vs_uniform_controlled(before: str, after: str, round_: int, slice_sql: str, control_sql: str, metric: str,
                          th: V5Thresholds | None = None, half: int | None = 1, boot: int = 2000, seed: int = 0) -> dict:
    """On the confirm half: (our change of the metric on the slice minus our change on the control slice) minus the
    same difference for the uniform lines' mean, paired by decision (difference in differences against a control,
    so that what this line's training does to every slice alike, the mined negatives included, cancels). The control
    is control_sql without the slice. The 95% interval combines a bootstrap over theorem groups (both slices' decisions
    resampled together) with the spread of the uniform seeds' differences, counted (1 + 1/seeds) times. Also the
    uncontrolled effect (v4's vs_uniform). Keys as vs_uniform's, so V.verdict reads it."""
    th = th or V5Thresholds()
    T.check_expression(slice_sql, T.DIAG_COLUMNS)
    T.check_expression(control_sql, T.DIAG_COLUMNS)
    u0, u1 = V.uniform_tables(round_ - 1), V.uniform_tables(round_)
    seeds = min(len(u0), len(u1))
    out = {"slice_sql": slice_sql, "control_sql": control_sql, "metric": metric, "round": round_,
           "uniform_seeds": seeds, "effect": None, "controlled": False}
    if seeds == 0:
        out["why"] = f"no uniform tables for round {round_}"
        return out
    e = T.PER_DECISION[metric]
    con = db.connect()
    joins, cols = [], []
    for i in range(seeds):
        joins.append(f"join (select part, row, {e} as v from '{u0[i]}') ub{i} on ub{i}.part = b.part and ub{i}.row = b.row "
                     f"join (select part, row, {e} as v from '{u1[i]}') ua{i} on ua{i}.part = b.part and ua{i}.row = b.row")
        cols.append(f"ua{i}.v - ub{i}.v as du{i}")
    db.run(con, f"""create table pair as
        select b.*, a.v - b.v0 as d_ours, {', '.join(cols)}
        from (select *, {e} as v0 from ({T.diag_view(before, half)})) b
             join (select part, row, {e} as v from '{after}') a on a.part = b.part and a.row = b.row
             {' '.join(joins)}""")
    db.run(con, f"""create table side as select *, case when coalesce(({slice_sql}), false) then 1
                                                       when coalesce(({control_sql}), false) then 0 end as s from pair""")
    du = ", ".join(f"sum(du{i})" for i in range(seeds))
    rows = db.rows(con, f"select grp, s, count(*), sum(d_ours), {du} from side where s is not null group by grp, s")
    if not rows:
        out["why"] = "no decision of the slice is scored in every table"
        return out
    groups = sorted({r[0] for r in rows})
    gi = {g: i for i, g in enumerate(groups)}
    A = np.zeros((2, len(groups), 2 + seeds))  # side, group, (n, d_ours, du_i...)
    for r in rows:
        A[int(r[1]), gi[r[0]]] = r[2:]
    nS, nC = A[1, :, 0].sum(), A[0, :, 0].sum()
    out.update(decisions=int(nS), control_decisions=int(nC), groups=len(groups))
    if nS == 0:
        out["why"] = "no decision of the slice is scored in every table"
        return out

    def est(S: np.ndarray, C: np.ndarray, controlled: bool) -> tuple[float, np.ndarray]:
        """(our effect, the uniform seeds' differences) from per-group sums of the slice (S) and control (C)."""
        ns, nc = S[..., 0].sum(-1), C[..., 0].sum(-1)
        ours = S[..., 1].sum(-1) / ns
        uni = S[..., 2:].sum(-2) / ns[..., None]
        if controlled:
            ours = ours - C[..., 1].sum(-1) / nc
            uni = uni - C[..., 2:].sum(-2) / nc[..., None]
        return ours - uni.mean(-1), uni

    controlled = nC >= th.min_control_decisions
    eff, uni = est(A[1], A[0], controlled)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(groups), (boot, len(groups)))
    bs, _ = est(A[1][idx], A[0][idx], controlled)
    bs = bs[np.isfinite(bs)]
    se_boot = float(bs.std())
    var_seed = float(np.var(uni, ddof=1)) if seeds > 1 else 0.0
    se = math.sqrt(se_boot ** 2 + var_seed * (1 + 1 / seeds))
    s = V._better(metric)
    raw, _ = est(A[1], A[0], False)
    out.update({
        "controlled": bool(controlled), "effect": float(eff), "ci95": [float(eff - 1.96 * se), float(eff + 1.96 * se)],
        "improvement": float(-s * eff),
        "improvement_ci95": sorted([float(-s * (eff - 1.96 * se)), float(-s * (eff + 1.96 * se))]),
        "uncontrolled_improvement": float(-s * raw),
        "ours_change": float(A[1, :, 1].sum() / nS), "uniform_change": float(A[1, :, 2:].sum(0).mean() / nS),
        "ours_change_control": float(A[0, :, 1].sum() / nC) if nC else None,
        "uniform_change_control": float(A[0, :, 2:].sum(0).mean() / nC) if nC else None,
        "se_bootstrap": se_boot, "sd_seed": math.sqrt(var_seed)})
    if not controlled:
        out["why_uncontrolled"] = f"the control slice has {int(nC)} decisions (need {th.min_control_decisions})"
    return out
