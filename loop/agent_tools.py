"""What the agent can see and do, and the code that checks what it submits.

The agent never gets a file path or a Python object. Each stage gets a DuckDB connection that holds only the
tables that stage may read, with external access switched off, plus a few tools:

  stage A (diagnose)   tables diag (discover half only), lemma.   Tools: run_sql, show_examples, slice_history,
                                                                         submit_weakness
  stage B (rules)      tables pool, lemma, weakness.              Tools: query_pool, slice_history, submit_rule,
                                                                         run_pilot (only with --pilots optional)
  stage C (allocate)   no table.                                  Tool:  submit_allocation

Everything it submits is checked here, on data it cannot read: a weakness is recomputed on the confirm half,
a rule's weights on the whole pool. The numbers on a weakness card come from this file, never from the agent.

After a round has trained, the script (not the agent) checks every rule the round used:
paired_effect compares, on the same confirm-half decisions, how mean ln(1 + rank_in_kind) moved on the rule's
slice and on its comparison decisions; verdict_new / verdict_confirmed turn that into a verdict, and carry_over
turns the verdicts into the rules and shares the next round keeps without the agent resubmitting them.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np

import db
from common import TABLES

# Columns a submitted condition may use. Not claim, grp or row: a weakness or a rule is about a kind of
# decision or theorem, never a named one.
DIAG_COLUMNS = {
    "part", "session", "part_depth", "origin", "kind", "step", "step_frac", "claim_decisions", "claim_tree_depth",
    "style", "stmt_len", "n_inst", "n_split", "n_cite", "n_cand", "goal_width", "nv", "n_exists", "children",
    "changes_goal", "k_from_end", "v_is_fresh", "inst_closes", "inst_closes_w", "inst_feat_rank",
    "lemma_synthetic", "lemma_is_def", "lemma_cites_part", "lemma_cites_all", "cite_overlap", "cite_overlap_rank",
}
MODEL_COLUMNS = {"rank", "nll", "rank_in_kind", "p_inst", "p_split", "p_cite", "top_kind", "top1", "top10",
                 "prev_rank", "prev_rank_in_kind"}
POOL_COLUMNS = {
    "part", "session", "part_depth", "origin", "decisions", "usable", "n_inst", "n_cite", "n_cut", "n_split",
    "tree_depth", "root_width", "max_width", "lemmas_cited", "synthetic_cites", "min_lemma_freq", "style",
    "n_methods", "prf_lines", "assumes", "iff", "eq", "quant", "stmt_len", "group_kind", "n_users", "times_sampled",
    "part_lemmas",
}
SQL_WORDS = {
    "and", "or", "not", "in", "is", "null", "true", "false", "between", "like", "ilike", "case", "when", "then",
    "else", "end", "cast", "as", "int", "integer", "double", "float", "varchar", "abs", "least", "greatest", "ln",
    "log", "log2", "log10", "sqrt", "pow", "power", "exp", "coalesce", "floor", "ceil", "round", "length", "lower",
    "upper", "starts_with", "ends_with", "contains", "regexp_matches", "if", "nullif", "ifnull",
}
# "rank" is the mean of ln(1 + rank_in_kind): every decision counts, not only those near the top, so it shows a
# change where top1 is stuck at 0. A difference of -0.69 halves the rank; -0.3 moves it about a quarter up.
# top1 and top10 rank the move among ALL candidates (every move kind); "rank" only among its own kind's.
# "kind_nll" is -ln of the probability the model gives the decision's move kind as a whole: how well it picks
# between INST, SPLIT and CITE, apart from which move of that kind (added 2026-11-18 after v2_opus_s0 round 1).
PER_DECISION = {"top1": "(rank = 0)::double", "top10": "(rank < 10)::double", "nll": "nll",
                "rank": "ln(1 + rank_in_kind)",
                "kind_nll": "-ln(greatest(case kind when 'INST' then p_inst when 'SPLIT' then p_split "
                            "else p_cite end, 1e-12))"}
METRICS = {k: f"avg({v})" for k, v in PER_DECISION.items()}
LOWER_IS_BETTER = {"nll", "rank", "kind_nll"}
PREDICTION_METRICS = ("rank", "top1", "top10", "kind_nll")
KINDS = ("INST", "SPLIT", "CITE")


class Rejected(Exception):
    """A submission the checks refuse; the message goes back to the agent."""


def check_expression(sql: str, allowed: set[str]) -> None:
    """A condition or weight expression: one SQL expression over the allowed columns, nothing else."""
    if len(sql) > 600:
        raise Rejected("expression longer than 600 characters")
    bare = re.sub(r"'[^']*'", "''", sql)
    if re.search(r"[;]|--|/\*", bare):
        raise Rejected("no ';' or comments in an expression")
    for word in re.findall(r"[A-Za-z_][A-Za-z_0-9]*", bare):
        if word.lower() not in SQL_WORDS and word not in allowed:
            raise Rejected(f"'{word}' is not an allowed column or function; columns: {sorted(allowed)}")


def diag_view(eval_parquet: str, half: int | None) -> str:
    cond = "" if half is None else f"where e.half = {half}"
    return f"""
        select e.* exclude (grp, row), e.n_inst + e.n_split + e.n_cite as n_cand,
               (e.rank = 0) as top1, (e.rank < 10) as top10, e.grp, e.row,
               c.session, c.part_depth, c.decisions as claim_decisions, c.tree_depth as claim_tree_depth,
               c.style, c.stmt_len
        from '{eval_parquet}' e join '{TABLES / 'claims.parquet'}' c using (part, claim) {cond}"""


def locked(con: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyConnection:
    db.run(con, "set enable_external_access = false")
    db.run(con, "set lock_configuration = true")
    return con


def stage_a_db(eval_parquet: str, prev_parquet: str | None = None) -> duckdb.DuckDBPyConnection:
    """The discover half and the lemma table: all stage A may query. With the previous model's evaluation, diag
    also has prev_rank and prev_rank_in_kind: that model's ranks for the same decisions (null where it lacks one)."""
    con = db.connect()
    if prev_parquet:
        db.run(con, f"""create table diag as
            select v.* exclude (grp, row), p.rank as prev_rank, p.rank_in_kind as prev_rank_in_kind
            from ({diag_view(eval_parquet, 0)}) v
                 left join (select part, row, rank, rank_in_kind from '{prev_parquet}') p
                 on v.part = p.part and v.row = p.row""")
    else:
        db.run(con, f"""create table diag as select * exclude (grp, row), null::bigint as prev_rank,
                        null::bigint as prev_rank_in_kind from ({diag_view(eval_parquet, 0)})""")
    db.run(con, f"create table lemma as select * from '{TABLES / 'lemmas.parquet'}'")
    return locked(con)


def history_db(tables: list[tuple[str, str]]) -> duckdb.DuckDBPyConnection:
    """Every earlier model's evaluation (discover half), for slice_history: [(label, eval parquet), ...] in order."""
    con = db.connect()
    db.run(con, "create table hist as select 0 as model_no, '' as model, * from "
                f"({diag_view(tables[0][1], 0)}) limit 0")
    for i, (label, f) in enumerate(tables):
        db.run(con, f"insert into hist select {i}, ?, * from ({diag_view(f, 0)})", [label])
    return con


def slice_history(con_hist, where: str) -> str:
    """A slice's numbers under every earlier model, on the discover half (the confirm half stays for the checks)."""
    try:
        check_expression(where, DIAG_COLUMNS)
        rows = db.rows(con_hist, f"""select model, count(*), avg(ln(1 + rank_in_kind)), avg(top1::double),
                                            avg(top10::double), avg(nll), median(rank)
                                     from hist where ({where}) group by model_no, model order by model_no""")
    except (Rejected, db.Error) as e:
        return f"ERROR: {str(e)[:300]}"
    if not rows:
        return "no decision matches"
    lines = ["model | decisions | rank (mean ln(1+rank_in_kind), lower is better) | top1 | top10 | nll | median_rank"]
    lines += [" | ".join(_fmt(x) for x in r) for r in rows]
    return "\n".join(lines)


def confirm_db(eval_parquet: str) -> duckdb.DuckDBPyConnection:
    """The confirm half, for the checks only."""
    con = db.connect()
    db.run(con, f"create table diag as {diag_view(eval_parquet, 1)}")
    return locked(con)


def pool_db(samples_parquet: str | list[str] | None = None, lock: bool = True) -> duckdb.DuckDBPyConnection:
    """The training pool's claims with their static attributes and how often training has drawn them
    (summed over every samples.parquet given: one per round so far). lock=False leaves the connection open for
    more tables (run_round_v4 adds pool_decisions), to be locked by the caller."""
    con = db.connect()
    files = [samples_parquet] if isinstance(samples_parquet, str) else list(samples_parquet or [])
    quoted = ["'" + Path(f).as_posix().replace("'", "''") + "'" for f in files]  # SQL literals, not Python repr
    src = "read_parquet([" + ", ".join(quoted) + "])"
    drawn = (f"(select part, claim, count(*) n from {src} group by 1, 2)" if files
             else "(select '' part, '' claim, 0 n)")
    db.run(con, f"""
        create table pool as
        select c.part, c.claim, c.session, c.part_depth, c.origin, c.decisions,
               c.n_inst + c.n_split + c.n_cite as usable, c.n_inst, c.n_cite, c.n_cut, c.n_split, c.tree_depth,
               c.root_width, c.max_width, c.lemmas_cited, c.synthetic_cites, c.min_lemma_freq, c.style, c.n_methods,
               c.prf_lines, c.assumes, c.iff, c.eq, c.quant, c.stmt_len, c.group_kind, c.n_users,
               coalesce(d.n, 0) as times_sampled, coalesce(pl.n, 0) as part_lemmas
        from '{TABLES / 'claims.parquet'}' c left join {drawn} d using (part, claim)
             left join (select part, count(*) n from '{TABLES / 'lemmas.parquet'}' group by part) pl using (part)
        where c.agent_split = 'train' and c.outcome = 'ok' and c.n_inst + c.n_split + c.n_cite > 0""")
    db.run(con, f"create table lemma as select * from '{TABLES / 'lemmas.parquet'}'")
    return locked(con) if lock else con


def run_sql(con: duckdb.DuckDBPyConnection, query: str, max_rows: int = 50) -> str:
    """A read-only query for the agent: its first rows as text, or the error."""
    if not re.match(r"\s*(select|with|describe|summarize)\b", query, re.I):
        return "ERROR: only SELECT, WITH, DESCRIBE and SUMMARIZE queries are allowed"
    try:
        cols, rows = db.head(con, query, max_rows + 1)
    except Exception as e:  # the message is what the agent needs to fix the query
        return f"ERROR: {type(e).__name__}: {str(e)[:500]}"
    lines = [" | ".join(cols)] + [" | ".join(_fmt(x) for x in r) for r in rows[:max_rows]]
    if len(rows) > max_rows:
        lines.append(f"... (only the first {max_rows} rows are shown)")
    return "\n".join(lines)


def _fmt(x) -> str:
    return f"{x:.4g}" if isinstance(x, float) else str(x)


def slice_stats(con, where: str, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Per theorem group in the slice: its decisions and the sum of the metric's per-decision value."""
    rows = db.rows(con, f"select grp, count(*), sum({PER_DECISION[metric]}) from diag where ({where}) group by grp")
    return np.array([r[1] for r in rows], dtype=float), np.array([r[2] for r in rows], dtype=float)


def compare_slices(con, where: str, other: str, metric: str, boot: int = 1000, seed: int = 0) -> dict:
    """The metric on a slice and on a comparison slice, with a bootstrap over theorem groups (decisions of
    one theorem and its helper lemmas are not independent)."""
    rng = np.random.default_rng(seed)
    out = {}
    means = []
    for name, cond in (("slice", where), ("rest", other)):
        n, s = slice_stats(con, cond, metric)
        out[name] = {"decisions": int(n.sum()), "groups": len(n), "value": float(s.sum() / max(1.0, n.sum()))}
        if len(n):
            idx = rng.integers(0, len(n), (boot, len(n)))
            means.append(s[idx].sum(1) / np.maximum(1.0, n[idx].sum(1)))
        else:
            means.append(np.zeros(boot))
    gap = means[0] - means[1]
    out["gap"] = out["slice"]["value"] - out["rest"]["value"]
    out["gap_ci95"] = [float(np.quantile(gap, 0.025)), float(np.quantile(gap, 0.975))]
    return out


@dataclass
class Thresholds:
    min_decisions: int = 100   # of the slice, on the confirm half
    min_groups: int = 20
    min_gap: float = 0.10      # top1 / top10: slice worse than the rest by this much
    min_gap_nll: float = 0.5   # nll: slice worse by this many nats
    min_gap_rank: float = 0.5  # rank (mean ln(1 + rank_in_kind)): slice worse by this much
    min_rule_claims: int = 200
    max_claim_share: float = 0.01
    min_uniform_share: float = 0.30
    max_pilots: int = 3
    # Shares of the plan
    max_new_share: float = 0.20      # one new rule, without a pilot
    max_piloted_share: float = 0.40  # one new rule whose (optional) pilot showed a clear gain
    max_new_total: float = 0.40      # all new rules of a round
    max_rules_total: float = 0.70    # every rule of the plan, carried-over ones included
    min_rule_share: float = 0.05     # a rule whose share would fall below this is dropped
    max_new_rules: int = 2
    max_overlap: float = 0.20        # of two new rules' prediction slices, as a share of the smaller one
    # Verdicts on the confirm half, in the unit of the prediction's (or guard's) metric: rank (mean
    # ln(1 + rank_in_kind)) and nll in nats, top1/top10 (all moves) as a share of decisions, kind_nll in nats
    effect_min: float = 0.30         # effective: the slice moved at least this much more than its comparison
    harm_min: float = 0.30           # harmful: a guard slice got worse by at least this much
    regress_min: float = 0.30        # regressed: a confirmed rule's slice lost at least this much
    effect_min_top: float = 0.03
    harm_min_top: float = 0.03
    regress_min_top: float = 0.03
    effect_min_kind: float = 0.10
    harm_min_kind: float = 0.10
    regress_min_kind: float = 0.10
    # The kind check: per origin and move kind, the choice between move kinds must not get worse
    kind_top1_drop: float = 0.02     # top1 among all moves fell by at least this share, interval below 0
    kind_nll_rise: float = 0.10      # or kind_nll rose by at least this, interval above 0
    repair_share: float = 0.10       # while an origin is harmed against round 0, this much of uniform sampling
                                     # draws that origin's theorems only, with their natural mix of move kinds
    # Rules pick theorems only: CITE-only / INST-only draws pulled SPLIT top1 down even with
    # the in-kind loss, so kind_weights are refused unless a line asks for them (run_round --kind-weights on)
    allow_kind_weights: bool = False
    # Confidence: the agent's probability that the next round's check judges a new rule effective
    confidence_min: float = 0.70     # at or above it: one more round at the full share when a check is unclear,
                                     # and the agent cannot withdraw the rule without a measured harm
    calib_min_n: int = 3             # the protection stops once this many high-confidence rules have been checked
    calib_min_rate: float = 0.50     # ...and fewer than this share of them was judged effective
    # Smoke test of a new rule
    smoke_vram_gb: float = 24.0
    smoke_slowdown: float = 1.5


def check_weakness(con_confirm, sub: dict, th: Thresholds) -> dict:
    """Recomputes a submitted weakness on the confirm half. Returns the card, or raises Rejected."""
    where, metric = sub["where_sql"], sub.get("metric", "top10")
    if metric not in METRICS:
        raise Rejected(f"metric must be one of {sorted(METRICS)}")
    lower = metric in LOWER_IS_BETTER
    check_expression(where, DIAG_COLUMNS)
    other = sub.get("compare_sql") or f"not ({where})"
    check_expression(other, DIAG_COLUMNS)
    try:
        kinds = [r[0] for r in db.rows(con_confirm, f"select distinct kind from diag where ({where})")]
        if not sub.get("compare_sql") and kinds:  # by default compare within the slice's own move kinds
            other = f"not ({where}) and kind in ({', '.join(repr(k) for k in kinds)})"
        res = compare_slices(con_confirm, where, other, metric)
        rank = res if metric == "rank" else compare_slices(con_confirm, where, other, "rank")
    except db.Error as e:
        raise Rejected(f"SQL error: {str(e)[:300]}")
    s = res["slice"]
    if s["decisions"] < th.min_decisions or s["groups"] < th.min_groups:
        raise Rejected(f"too small on the confirm half: {s['decisions']} decisions of {s['groups']} theorem groups "
                       f"(need {th.min_decisions} and {th.min_groups})")
    worse = res["gap"] if lower else -res["gap"]
    need = {"nll": th.min_gap_nll, "rank": th.min_gap_rank}.get(metric, th.min_gap)
    lo, hi = res["gap_ci95"]
    sure = lo > 0 if lower else hi < 0
    if worse < need or not sure:
        raise Rejected(f"not confirmed: on the confirm half the slice's {metric} is {s['value']:.3f} against "
                       f"{res['rest']['value']:.3f} for the comparison, gap {res['gap']:+.3f}, 95% interval "
                       f"[{lo:+.3f}, {hi:+.3f}] (need a gap of {need} with the interval excluding 0)")
    return {"name": sub["name"], "where_sql": where, "compare_sql": other, "metric": metric,
            "explanation": sub.get("explanation", ""), "confirm": res,
            "confirm_rank": {"slice": rank["slice"]["value"], "comparison": rank["rest"]["value"]}}


def kind_vector(kind_weights: dict | None) -> np.ndarray:
    """Multipliers for INST, SPLIT, CITE decisions (all 1 without kind_weights)."""
    if not kind_weights:
        return np.ones(3)
    return np.array([float(kind_weights.get(k, 1.0)) for k in KINDS])


def neutral_fraction(counts: np.ndarray, kind_weights: dict | None) -> np.ndarray:
    """Per claim and kind (INST, SPLIT, CITE), the share of a rule's draws that keep the claim's natural mix of
    move kinds: with multipliers k, min(k over the kinds the claim has) / k. These draws are trained with the loss
    over all candidates; the rest (the excess of a favoured kind) only with the loss over the decision's own kind
    (kindloss patch), so that a rule which favours a kind does not teach the model that this kind is more often
    right. 1 everywhere without kind_weights; 0 everywhere for a rule that leaves out a kind the claim has."""
    k = kind_vector(kind_weights)
    if np.allclose(k, k[0]):
        return np.ones_like(counts, dtype=float)
    present = counts > 0
    mn = np.where(present, k[None, :], np.inf).min(1)
    mn = np.where(np.isfinite(mn), mn, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(k[None, :] > 0, mn[:, None] / k[None, :], 0.0)
    return np.clip(f, 0.0, 1.0)


def rule_mass(con_pool, weight_sql: str, kind_weights: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A rule's draws on its own: per pool claim (ordered by part, claim) and kind, the expected share of draws.
    A claim is favoured by weight_sql; its decisions are then drawn in proportion to their kind's multiplier, so a
    decision's probability is weight / usable * multiplier. Returns (mass[claims, 3] summing to 1, counts[claims, 3])."""
    rows = db.rows(con_pool, f"select ({weight_sql})::double, n_inst, n_split, n_cite, usable "
                             f"from pool order by part, claim")
    a = np.array(rows, dtype=float)
    w, n, usable = a[:, 0], a[:, 1:4], a[:, 4]
    if not np.isfinite(w).all() or (w < 0).any():
        raise Rejected("weights must be finite and not negative for every pool claim (use coalesce for nulls)")
    m = w[:, None] * n * kind_vector(kind_weights)[None, :] / usable[:, None]
    total = m.sum()
    if total <= 0:
        raise Rejected("the rule gives no decision any weight")
    return m / total, n


def check_rule(con_pool, sub: dict, weaknesses: dict, th: Thresholds) -> dict:
    """Checks a sampling rule: its weights (and kind multipliers) on the pool and the form of its prediction."""
    if sub.get("weakness") not in weaknesses:
        raise Rejected(f"weakness must be one of {sorted(weaknesses)}")
    expr = sub["weight_sql"]
    check_expression(expr, POOL_COLUMNS)
    kw = sub.get("kind_weights") or None
    if kw:
        k = kind_vector(kw)
        if set(kw) - set(KINDS) or not np.isfinite(k).all() or (k < 0).any() or k.sum() == 0:
            raise Rejected("kind_weights needs non-negative INST, SPLIT and CITE multipliers, not all 0")
        if np.allclose(k, k[0]):
            kw = None  # equal multipliers change nothing
        elif not th.allow_kind_weights:
            raise Rejected("kind_weights are switched off in this line: a rule only picks theorems, and every "
                           "decision of a drawn theorem is trained with the full loss. Drawing one move kind (CITE-only, "
                           "INST-only) raised that kind's ranking but pulled SPLIT top1 down in the same theorems "
                           "(v2_opus_s0 rounds 1-2), even when those draws were trained inside their kind only. "
                           "Submit the rule without kind_weights")
    try:
        mass, n = rule_mass(con_pool, expr, kw)
    except (db.Error, TypeError, ValueError) as e:
        raise Rejected(f"SQL error: {str(e)[:300]}")
    share = mass.sum(1)
    pos = int((share > 0).sum())
    if pos < th.min_rule_claims:
        raise Rejected(f"only {pos} pool claims get draws (need {th.min_rule_claims})")
    if share.max() > th.max_claim_share:
        raise Rejected(f"one claim would get {share.max():.1%} of the rule's draws (limit {th.max_claim_share:.0%})")
    if not kw and np.allclose(share, share[0]):
        raise Rejected("the rule gives every claim the same weight: that is uniform sampling")
    pred = sub.get("prediction") or {}
    for key in ("slice_sql", "metric", "at_least"):
        if key not in pred:
            raise Rejected("prediction needs slice_sql, metric and at_least")
    if pred["metric"] not in PREDICTION_METRICS:
        raise Rejected(f"prediction metric must be one of {', '.join(PREDICTION_METRICS)}")
    check_expression(pred["slice_sql"], DIAG_COLUMNS)
    guard = pred.get("guard")
    if guard:
        if not {"slice_sql", "metric", "max_drop"} <= set(guard) or guard["metric"] not in PREDICTION_METRICS:
            raise Rejected(f"a guard needs slice_sql, metric ({', '.join(PREDICTION_METRICS)}) and max_drop")
        check_expression(guard["slice_sql"], DIAG_COLUMNS)
    conf = sub.get("confidence")  # older scripted submissions have none
    if conf is not None:
        conf = float(conf)
        if not 0.0 <= conf <= 1.0:
            raise Rejected("confidence is a probability: a number from 0 to 1")
    named = np.array([r[0] for r in db.rows(con_pool, "select origin = 'NAMED' from pool order by part, claim")])
    n_eff = float(1.0 / (share ** 2).sum())
    full = mass * neutral_fraction(n, kw)
    return {"weakness": sub["weakness"], "hypothesis": sub.get("hypothesis", ""), "weight_sql": expr,
            "kind_weights": kw, "prediction": pred, "confidence": conf,
            "pool": {"claims_with_weight": pos, "effective_claims": round(n_eff),
                     "largest_claim_share": float(share.max()),
                     "full_loss_share": round(float(full.sum()), 4),
                     "draws_by_kind": {k: round(float(mass[:, i].sum()), 4) for i, k in enumerate(KINDS)},
                     "named_draws_by_kind": {k: round(float(mass[named, i].sum()), 4) for i, k in enumerate(KINDS)}}}


def check_allocation(sub: dict, new_rules: dict, base: dict, th: Thresholds, piloted: set | None = None) -> dict:
    """The agent's shares for this round's new rules and for uniform sampling. `base` holds the shares the script
    carried over from earlier rounds; they are fixed. `piloted`: new rules whose pilot showed a clear gain."""
    uniform = float(sub.get("uniform_share", 0))
    shares = {r["rule"]: float(r["share"]) for r in sub.get("rules", [])}
    for name, s in shares.items():
        if name in base:
            raise Rejected(f"{name!r} is in the base plan: its share ({base[name]:.2f}) is set by the script")
        if name not in new_rules:
            raise Rejected(f"unknown rule {name!r}; this round's rules: {sorted(new_rules)}")
        if s < 0:
            raise Rejected("shares cannot be negative")
        cap = th.max_piloted_share if name in (piloted or set()) else th.max_new_share
        if s > cap + 1e-9:
            raise Rejected(f"{name!r} may get at most {cap:.0%}" + ("" if name in (piloted or set()) else
                           " (a new rule without a pilot that showed a clear gain)"))
    new_total, base_total = sum(shares.values()), sum(base.values())
    if new_total > th.max_new_total + 1e-9:
        raise Rejected(f"the new rules get {new_total:.0%} together (at most {th.max_new_total:.0%})")
    if base_total + new_total > th.max_rules_total + 1e-9:
        raise Rejected(f"the base plan has {base_total:.0%}, so the new rules can get at most "
                       f"{max(0.0, th.max_rules_total - base_total):.0%} together (all rules at most {th.max_rules_total:.0%})")
    total = uniform + new_total + base_total
    if abs(total - 1.0) > 1e-6:
        raise Rejected(f"uniform {uniform:.3f} + new rules {new_total:.3f} + base plan {base_total:.3f} = {total:.3f}, not 1")
    if uniform < th.min_uniform_share - 1e-9:
        raise Rejected(f"uniform_share must be at least {th.min_uniform_share}")
    return {"uniform_share": uniform, "rules": {**base, **{k: v for k, v in shares.items() if v > 0}},
            "new": shares, "base": dict(base), "reason": sub.get("reason", "")}


def base_allocation(base: dict, reason: str) -> dict:
    """The plan when the agent adds nothing: the carried-over rules, the rest uniform."""
    return {"uniform_share": 1.0 - sum(base.values()), "rules": dict(base), "new": {}, "base": dict(base),
            "reason": reason}


# The checks after a round

def _per_group(con, sql: str) -> tuple[np.ndarray, ...]:
    rows = db.rows(con, sql)
    if not rows:
        return tuple(np.zeros(0) for _ in range(4))
    a = np.array([r[1:] for r in rows], dtype=float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def _pair_db(before: str, after: str, half: int | None, metric: str = "rank") -> duckdb.DuckDBPyConnection:
    """Decisions scored in both tables: before's static columns, d = after's minus before's per-decision value of
    the metric (PER_DECISION; by default ln(1 + rank_in_kind)), r_before = before's value."""
    expr = PER_DECISION[metric]
    con = db.connect()
    db.run(con, f"""create table pair as
        select b.*, a.v - b.v_before as d, b.v_before as r_before
        from (select *, {expr} as v_before from ({diag_view(before, half)})) b
             join (select part, row, {expr} as v from '{after}') a on a.part = b.part and a.row = b.row""")
    return con


def worse(x: dict, metric: str, key: str = "effect") -> tuple[float | None, list[float] | None]:
    """A change (an effect, or a slice's change) turned so that positive is worse whatever the metric: top1 and
    top10 are better when higher, rank, nll and kind_nll when lower. Returns the value and its 95% interval."""
    v, ci = x.get(key), x.get("ci95")
    if v is None:
        return None, None
    s = 1.0 if metric in LOWER_IS_BETTER else -1.0
    return s * v, sorted(s * c for c in ci)


def threshold(th: "Thresholds", name: str, metric: str) -> float:
    """effect_min, harm_min or regress_min in the metric's own unit: rank and nll in nats of ln-rank or nll,
    top1/top10 as a share of decisions, kind_nll in nats."""
    if metric in ("top1", "top10"):
        return getattr(th, name + "_top")
    if metric == "kind_nll":
        return getattr(th, name + "_kind")
    return getattr(th, name)


def paired_effect(before: str, after: str, target: str, comparison: str | None = None, half: int | None = 1,
                  boot: int = 2000, seed: int = 0, metric: str = "rank") -> dict:
    """How the metric (by default mean ln(1 + rank_in_kind)) moved from one model's evaluation table to another's,
    on the decisions both scored: on the target slice, on the comparison decisions (by default the other decisions
    of the target's move kinds), and the difference of the two ("effect", after minus before, target minus
    comparison: for rank negative means the target improved more, for top1 positive does; see worse()), with a 95%
    interval from a bootstrap over theorem groups. Conditions are over diag's static columns."""
    check_expression(target, DIAG_COLUMNS)
    con = _pair_db(before, after, half, metric)
    if comparison is None:
        kinds = [r[0] for r in db.rows(con, f"select distinct kind from pair where ({target}) order by 1")]
        comparison = f"not ({target}) and kind in ({', '.join(repr(k) for k in kinds) or repr('')})"
    check_expression(comparison, DIAG_COLUMNS)
    t, c = f"coalesce(({target}), false)", f"coalesce(({comparison}), false)"
    tn, td, cn, cd = _per_group(con, f"""select grp, sum(t::int), sum(case when t then d else 0 end),
            sum((c and not t)::int), sum(case when c and not t then d else 0 end)
            from (select grp, {t} as t, {c} as c, d from pair) where t or c group by grp""")
    tb = db.one(con, f"select count(*), avg(r_before), avg(r_before + d) from pair where {t}")
    cb = db.one(con, f"select count(*), avg(r_before), avg(r_before + d) from pair where {c} and not {t}")
    out = {"target_sql": target, "comparison_sql": comparison, "metric": metric,
           "target": {"decisions": int(tb[0]), "groups": int((tn > 0).sum()), "before": tb[1], "after": tb[2]},
           "comparison": {"decisions": int(cb[0]), "groups": int((cn > 0).sum()), "before": cb[1], "after": cb[2]},
           "effect": None, "ci95": None}
    if tn.sum() == 0 or cn.sum() == 0:
        return out
    est = lambda i: (td[i].sum(-1) / np.maximum(tn[i].sum(-1), 1e-12)) - (cd[i].sum(-1) / np.maximum(cn[i].sum(-1), 1e-12))
    rng = np.random.default_rng(seed)
    bs = est(rng.integers(0, len(tn), (boot, len(tn))))
    out["target"]["change"] = float(td.sum() / tn.sum())
    out["comparison"]["change"] = float(cd.sum() / cn.sum())
    out["effect"] = float(est(np.arange(len(tn))))
    out["ci95"] = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
    return out


def slice_change(before: str, after: str, where: str, half: int | None = 1, boot: int = 2000, seed: int = 0,
                 metric: str = "rank") -> dict:
    """How the metric (by default mean ln(1 + rank_in_kind)) moved on one slice (after minus before, same
    decisions), with a 95% interval over theorem groups. Used for guard slices, the kind check, and pilots
    (before = the uniform copy, after = the rule's)."""
    check_expression(where, DIAG_COLUMNS)
    con = _pair_db(before, after, half, metric)
    n, s, _, _ = _per_group(con, f"select grp, count(*), sum(d), 0, 0 from pair where coalesce(({where}), false) "
                                 f"group by grp")
    out = {"slice_sql": where, "metric": metric, "decisions": int(n.sum()), "groups": len(n), "change": None,
           "ci95": None}
    if n.sum() == 0:
        return out
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), (boot, len(n)))
    bs = s[idx].sum(1) / np.maximum(n[idx].sum(1), 1e-12)
    out["change"] = float(s.sum() / n.sum())
    out["ci95"] = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
    return out


def _harm_by_guard(guard: dict | None, th: Thresholds) -> bool:
    if not guard or guard.get("change") is None:
        return False
    m = guard.get("metric", "rank")
    v, ci = worse(guard, m, "change")
    return bool(v >= threshold(th, "harm_min", m) and ci[0] > 0)


def _fmt_eff(e: dict) -> str:
    unit = "" if e.get("metric", "rank") == "rank" else f" {e['metric']}"
    return f"{e['effect']:+.3f} [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}]{unit}"


def _fmt_guard(g: dict) -> str:
    return f"{g['change']:+.3f} {[round(c, 3) for c in g['ci95']]} {g.get('metric', 'rank')}"


def verdict_new(eff: dict, guard: dict | None, rollback: bool, th: Thresholds, kind_harm: str | None = None
                ) -> tuple[str, str]:
    """A rule on trial: did its slice improve more than its comparison over the round it trained in? The effect is
    in the prediction's metric (eff["metric"]). kind_harm: the kind check found the choice between move kinds
    worse where this rule's full-loss draws go."""
    m = eff.get("metric", "rank")
    if rollback:
        return "harmful", "the round was rolled back"
    if eff["effect"] is None:
        return "unclear", "the slice or its comparison has no decision scored by both models"
    w, (lo, hi) = worse(eff, m)
    if lo > 0:
        return "harmful", f"the slice got worse relative to its comparison: {_fmt_eff(eff)}"
    if _harm_by_guard(guard, th):
        return "harmful_guard", f"the guard slice got worse by {_fmt_guard(guard)}"
    if kind_harm:
        return "harmful_guard", kind_harm
    need = threshold(th, "effect_min", m)
    if w <= -need and hi < 0:
        return "effective", f"the slice improved relative to its comparison: {_fmt_eff(eff)}"
    return "unclear", (f"no clear change: {_fmt_eff(eff)} (effective needs an improvement of at least {need} in "
                       f"{m}, with the interval on the better side of 0)")


def verdict_confirmed(reg: dict, guard: dict | None, th: Thresholds, kind_harm: str | None = None
                      ) -> tuple[str, str]:
    """A confirmed rule: has its slice kept, relative to its comparison, what it had when the rule was confirmed?"""
    m = reg.get("metric", "rank")
    if reg["effect"] is not None:
        w, ci = worse(reg, m)
        if w >= threshold(th, "regress_min", m) and ci[0] > 0:
            return "regressed", f"since it was confirmed the slice lost {_fmt_eff(reg)} relative to its comparison"
    if _harm_by_guard(guard, th):
        return "harmful_guard", f"the guard slice got worse by {_fmt_guard(guard)}"
    if kind_harm:
        return "harmful_guard", kind_harm
    if reg["effect"] is None:
        return "held", "nothing to compare (no decision scored by both models)"
    return "held", f"kept since confirmation: {_fmt_eff(reg)}"


ORIGINS = {"NAMED": "origin = 'NAMED'", "helper": "origin <> 'NAMED'"}


def kind_check(before: str, after: str, th: Thresholds, half: int | None = 1) -> dict:
    """Per origin (hand-written NAMED theorems, helper lemmas) and move kind, on the same confirm-half decisions:
    how top1 among ALL moves and kind_nll (how well the model picks the move kind) changed from before to after,
    with 95% intervals over theorem groups. A cell is harmed when top1 fell by at least kind_top1_drop or kind_nll
    rose by at least kind_nll_rise, with the interval on the worse side of 0. Rules are checked inside their move
    kind (ln(1 + rank_in_kind)); this check sees what those checks cannot: the model choosing the wrong kind."""
    cells, harmed = [], []
    for o, cond in ORIGINS.items():
        for k in KINDS:
            where = f"{cond} and kind = '{k}'"
            t1 = slice_change(before, after, where, half, metric="top1")
            kn = slice_change(before, after, where, half, metric="kind_nll")
            why = []
            if t1["change"] is not None and t1["change"] <= -th.kind_top1_drop and t1["ci95"][1] < 0:
                why.append(f"top1 {t1['change']:+.3f} [{t1['ci95'][0]:+.3f}, {t1['ci95'][1]:+.3f}]")
            if kn["change"] is not None and kn["change"] >= th.kind_nll_rise and kn["ci95"][0] > 0:
                why.append(f"kind_nll {kn['change']:+.3f} [{kn['ci95'][0]:+.3f}, {kn['ci95'][1]:+.3f}]")
            cell = {"origin": o, "kind": k, "decisions": t1["decisions"], "groups": t1["groups"],
                    "top1_change": t1["change"], "top1_ci95": t1["ci95"],
                    "kind_nll_change": kn["change"], "kind_nll_ci95": kn["ci95"], "harmed": bool(why),
                    "why": "; ".join(why)}
            cells.append(cell)
            if why:
                harmed.append(f"{o} {k}: {cell['why']}")
    return {"before": before, "after": after, "cells": cells, "harmed": harmed,
            "harmed_origins": sorted({c["origin"] for c in cells if c["harmed"]})}


def kind_check_text(kc: dict | None, label: str) -> str:
    if not kc:
        return f"({label}: nothing to compare yet)"
    lines = [f"{label} (confirm half; top1 among all moves, and kind_nll = -ln P(the move's kind); change = after "
             f"minus before, 95% interval over theorem groups):",
             "origin | kind | decisions | top1 change | kind_nll change | harmed"]

    def f(v, ci):
        return "n/a" if v is None else f"{v:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"

    for c in kc["cells"]:
        lines.append(f"{c['origin']} | {c['kind']} | {c['decisions']} | {f(c['top1_change'], c['top1_ci95'])} | "
                     f"{f(c['kind_nll_change'], c['kind_nll_ci95'])} | {'YES' if c['harmed'] else 'no'}")
    return "\n".join(lines)


def rule_reaches(card: dict, origin: str) -> bool:
    """Whether a rule's draws trained with the loss over all moves (its kind-neutral part, see neutral_fraction)
    include decisions of this origin: the only draws of a rule that can move the choice between move kinds."""
    pool = card.get("pool") or {}
    full = pool.get("full_loss_share")
    if full is None:  # cards from before the kindloss patch: from the kind weights
        k = kind_vector(card.get("kind_weights"))
        full = float(k.min() / k.max()) if k.max() > 0 else 0.0
    if full <= 0:
        return False
    named = sum((pool.get("named_draws_by_kind") or {}).values())
    total = sum((pool.get("draws_by_kind") or {}).values()) or 1.0
    return named > 0 if origin == "NAMED" else total - named > 1e-9


def confident(card: dict, th: Thresholds, protection: bool) -> bool:
    """A rule the agent gave at least th.confidence_min, while its record still earns that protection."""
    c = card.get("confidence")
    return bool(protection and c is not None and c >= th.confidence_min)


def calibration(records: list[dict], th: Thresholds) -> dict:
    """The agent's record: for each new rule's first check, the confidence it gave and whether the check said
    "effective". The protection of high confidence stops once at least calib_min_n high-confidence rules were
    checked and fewer than calib_min_rate of them were effective."""
    rs = [x for x in records if x.get("confidence") is not None]
    high = [x for x in rs if x["confidence"] >= th.confidence_min]
    k = sum(bool(x["effective"]) for x in high)
    protect = not (len(high) >= th.calib_min_n and k < th.calib_min_rate * len(high))
    return {"rules": len(rs), "mean_confidence": float(np.mean([x["confidence"] for x in rs])) if rs else None,
            "effective_share": float(np.mean([bool(x["effective"]) for x in rs])) if rs else None,
            "brier": float(np.mean([(x["confidence"] - bool(x["effective"])) ** 2 for x in rs])) if rs else None,
            "high_confidence": {"rules": len(high), "effective": k}, "protection": protect, "records": rs}


def calibration_text(cal: dict | None, th: Thresholds) -> str:
    if not cal or not cal["rules"]:
        return "(no rule with a confidence has been checked yet)"
    h = cal["high_confidence"]
    return (f"{cal['rules']} rules checked once; mean confidence given {cal['mean_confidence']:.2f}, share judged "
            f"effective {cal['effective_share']:.2f}, Brier score {cal['brier']:.3f} (0 is perfect). Rules given at "
            f"least {th.confidence_min}: {h['rules']}, of them effective: {h['effective']}. Protection of high "
            f"confidence: {'on' if cal['protection'] else 'OFF (high-confidence rules were mostly not confirmed)'}.")


def carry_over(rules: dict, checks: dict, round_: int, diag_table: str, th: Thresholds,
               protection: bool = True) -> tuple[dict, list[str]]:
    """The rules the next round keeps without the agent resubmitting them.

    rules: name -> {"card", "share", "status" ("trial" or "confirmed"), "since", "unclear_streak", "held_streak",
    "confirmed_round", "confirmed_diag", "confirmed_share"}: the plan the round just trained with.
    checks: name -> {"verdict", ...} from this round's checks. A trial rule the agent gave high confidence
    (confident()) gets one more round at its full share before unclear checks halve and drop it; nothing
    protects a rule judged harmful. Returns the rules for the next round and notes."""
    out, notes = {}, []
    for name, r in rules.items():
        r = dict(r)
        share, v = r["share"], checks.get(name, {}).get("verdict")
        if v == "harmful":
            notes.append(f"{name}: dropped, harmful")
            continue
        if v == "harmful_guard":
            share /= 2
            why = checks.get(name, {}).get("why") or "its guard slice got worse"
            notes.append(f"{name}: share halved to {share:.3f}: {why}")
        elif r["status"] == "trial":
            if v == "effective":
                r.update(status="confirmed", confirmed_round=round_, confirmed_diag=diag_table,
                         confirmed_share=share, held_streak=0)
                notes.append(f"{name}: confirmed, keeps {share:.3f}")
            elif v == "unclear":
                r["unclear_streak"] = r.get("unclear_streak", 0) + 1
                sure = confident(r["card"], th, protection)
                k = r["unclear_streak"] - (1 if sure else 0)  # high confidence buys one round at the full share
                why = f" (confidence {r['card']['confidence']} >= {th.confidence_min})" if sure else ""
                if k == 2:
                    share /= 2
                    notes.append(f"{name}: unclear {r['unclear_streak']} times, share halved to {share:.3f}{why}")
                elif k >= 3:
                    share = 0.0
                    notes.append(f"{name}: unclear {r['unclear_streak']} times, dropped{why}")
                else:
                    notes.append(f"{name}: unclear {r['unclear_streak']} time(s), keeps {share:.3f} for one more "
                                 f"round{why}")
        elif v == "regressed":
            share = max(share, r.get("confirmed_share", share))
            r["held_streak"] = 0
            notes.append(f"{name}: its slice regressed, share back to {share:.3f}")
        elif v == "held":
            r["held_streak"] = r.get("held_streak", 0) + 1
            if r["held_streak"] >= 2 and share / 2 >= th.min_rule_share:
                share /= 2
                r["held_streak"] = 0
                notes.append(f"{name}: held twice, trying half the share ({share:.3f}) as maintenance")
            else:
                notes.append(f"{name}: held, keeps {share:.3f}")
        if share < th.min_rule_share - 1e-12:
            if share > 0:
                notes.append(f"{name}: share {share:.3f} is below {th.min_rule_share}, dropped")
            continue
        r["share"] = share
        out[name] = r
    total = sum(r["share"] for r in out.values())
    if total > th.max_rules_total + 1e-12:
        f = th.max_rules_total / total
        for r in out.values():
            r["share"] *= f
        notes.append(f"the carried-over rules had {total:.2f} together; all scaled by {f:.3f} to {th.max_rules_total}")
    return out, notes


def pilot_harm(pilot: dict | None, th: Thresholds) -> bool:
    """An (optional) pilot that measured harm: the rule's slice, or its guard, clearly worse than under uniform."""
    for k in ("target", "guard"):
        x = ((pilot or {}).get("paired") or {}).get(k)
        if x and x.get("change") is not None and x["change"] >= th.harm_min and x["ci95"][0] > 0:
            return True
    return False


def overlap(con, a: str, b: str) -> float:
    """Decisions in both slices, as a share of the smaller slice."""
    n_a, n_b, n_ab = db.one(con, f"select sum(({a})::int), sum(({b})::int), sum((({a}) and ({b}))::int) from diag")
    small = min(n_a or 0, n_b or 0)
    return float(n_ab or 0) / small if small else 0.0


def metric_on(con, where: str, metric: str) -> dict:
    n, v = db.one(con, f"select count(*), {METRICS[metric]} from diag where ({where})")
    return {"decisions": int(n), "value": None if v is None else float(v)}


# Tool definitions (Anthropic Messages API format). Every tool is strict: the API then guarantees that a call's
# input matches the schema (required fields present, no extra ones), so a field cannot go missing or end up
# inside another field's text. Strict schemas need additionalProperties: false on every object.

def closed(schema: dict) -> dict:
    if schema.get("type") == "object":
        schema["additionalProperties"] = False
        for v in schema.get("properties", {}).values():
            closed(v)
    if schema.get("type") == "array":
        closed(schema["items"])
    return schema


def tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"name": name, "description": description, "strict": True,
            "input_schema": closed({"type": "object", "properties": properties, "required": required})}


STR = {"type": "string"}
METRIC3 = {"type": "string", "enum": ["rank", "top10", "top1"]}
SLICE_HISTORY = tool(
    "slice_history", "A slice's numbers under every earlier model of this run, on the discover half: decisions, "
    "rank (mean ln(1 + rank_in_kind), lower is better), top1, top10, nll and the median rank. Use it to see what "
    "earlier rounds' training did to a kind of decision.",
    {"where_sql": {"type": "string", "description": "SQL condition over diag's static columns"}}, ["where_sql"])
TOOLS_A = [
    tool("run_sql", "Run one read-only DuckDB SQL query on the tables `diag` (one row per scored decision of the "
         "discover half) and `lemma`. Returns at most 50 rows as text.", {"query": STR}, ["query"]),
    tool("show_examples", "Print up to 5 decisions of `diag` matching a condition: the goal's formulas, the move "
         "the human proof made and how the model ranked it.", {"where_sql": STR, "n": {"type": "integer"}},
         ["where_sql"]),
    SLICE_HISTORY,
    tool("submit_weakness", "Submit a kind of decision the model does clearly worse on. The condition is "
         "re-tested on held-back data you cannot see; you get the card or the reason it was refused.",
         {"name": STR, "where_sql": {"type": "string", "description": "SQL condition over diag's static columns"},
          "compare_sql": {"type": "string", "description": "optional condition for the comparison slice; default: "
                          "other decisions of the same move kinds"},
          "metric": {"type": "string", "enum": ["top1", "top10", "nll", "rank"]}, "explanation": STR},
         ["name", "where_sql", "metric", "explanation"]),
    tool("finish", "End this stage.", {"summary": STR}, ["summary"]),
]
NUM = {"type": "number"}
SUBMIT_RULE = tool(
    "submit_rule", "Submit a sampling rule for one weakness: a hypothesis, a weight for every pool theorem, "
    "optionally multipliers by move kind for the decisions drawn from those theorems, and a prediction a script "
    "will check after the next round. An accepted rule is smoke-tested (a few training steps) before it is kept.",
    {"name": STR, "weakness": STR,  # the short fields first, the free text last
     "weight_sql": {"type": "string", "description": "SQL expression over pool's columns: a non-negative number per "
                    "theorem; theorems are drawn in proportion to it"},
     "kind_weights": {"type": "object", "description": "optional: multipliers for the drawn theorem's decisions by move "
                      "kind, e.g. INST 0, SPLIT 0, CITE 1 to draw only CITE decisions",
                      "properties": {"INST": NUM, "SPLIT": NUM, "CITE": NUM}, "required": ["INST", "SPLIT", "CITE"]},
     "prediction": {"type": "object", "properties": {
         "slice_sql": STR, "metric": METRIC3,
         "at_least": {"type": "number", "description": "top1/top10: the value the slice reaches on the confirm half; "
                      "rank: how much more the slice's mean ln(1 + rank_in_kind) falls than its comparison's (positive)"},
         "guard": {"type": "object", "properties": {
             "slice_sql": STR, "metric": METRIC3,
             "max_drop": {"type": "number", "description": "top1/top10: the largest fall you accept; rank: the largest "
                          "rise of the guard slice's mean ln(1 + rank_in_kind)"}},
                   "required": ["slice_sql", "metric", "max_drop"]}},
                    "required": ["slice_sql", "metric", "at_least"]},
     "confidence": {"type": "number", "description": "your probability (0 to 1) that after the next round the "
                    "script's check judges this rule effective"},
     "hypothesis": STR},
    ["name", "weakness", "weight_sql", "prediction", "confidence", "hypothesis"])
RUN_PILOT = tool(
    "run_pilot", "Optional: train a copy of the current model for a few hundred steps with one submitted rule and, "
    "from the same start, with uniform sampling; returns the paired change of the rule's slice (rule minus uniform).",
    {"rule": STR}, ["rule"])


def submit_rule_tool(kind_weights: bool) -> dict:
    """SUBMIT_RULE, without the kind_weights field when the line refuses them."""
    if kind_weights:
        return SUBMIT_RULE
    t = json.loads(json.dumps(SUBMIT_RULE))
    del t["input_schema"]["properties"]["kind_weights"]
    t["description"] = ("Submit a sampling rule for one weakness: a hypothesis, a weight for every pool theorem (every "
                        "decision of a drawn theorem is trained), and a prediction a script will check after the next "
                        "round. An accepted rule is smoke-tested (a few training steps) before it is kept.")
    return t


def tools_b(pilots: bool, kind_weights: bool = False) -> list[dict]:
    return [tool("query_pool", "Run one read-only DuckDB SQL query on the tables `pool` (one row per training-pool "
                 "theorem, static attributes only), `lemma` and `weakness`.", {"query": STR}, ["query"]),
            SLICE_HISTORY, submit_rule_tool(kind_weights), *([RUN_PILOT] if pilots else []),
            tool("drop_rule", "Withdraw a rule you submitted this round (not one of the base plan). A rule you gave "
                 "high confidence can be withdrawn only after a measured harm, or after you resubmit it with a lower "
                 "confidence and say why.",
                 {"rule": STR, "reason": STR}, ["rule", "reason"]),
            tool("finish", "End this stage.", {"summary": STR}, ["summary"])]


TOOLS_B = tools_b(False)
TOOLS_C = [
    tool("submit_allocation", "Set the shares of this round's new rules and of uniform sampling. Together with the "
         "base plan's fixed shares they sum to 1.",
         {"uniform_share": {"type": "number"},
          "rules": {"type": "array", "items": {"type": "object", "properties": {
              "rule": STR, "share": {"type": "number"}}, "required": ["rule", "share"]}},
          "reason": STR}, ["uniform_share", "rules", "reason"]),
]


@dataclass
class StageState:
    """What a stage has accepted so far."""
    weaknesses: dict = field(default_factory=dict)
    rules: dict = field(default_factory=dict)        # this round's new rules (the base plan is separate)
    pilots: dict = field(default_factory=dict)
    smoke: dict = field(default_factory=dict)        # rule -> smoke test result, accepted or not
    allocation: dict | None = None
    rejected: list = field(default_factory=list)
    dropped: list = field(default_factory=list)      # rules the agent withdrew, with its reason
    summaries: dict = field(default_factory=dict)    # stage -> the summary the agent gave in finish
    submitted: int = 0                               # submissions of the current stage, accepted or not
    done: bool = False

    def as_json(self) -> str:
        return json.dumps({"weaknesses": self.weaknesses, "rules": self.rules, "pilots": self.pilots,
                           "smoke": self.smoke, "allocation": self.allocation, "rejected": self.rejected,
                           "dropped": self.dropped, "summaries": self.summaries}, indent=1, ensure_ascii=False)
