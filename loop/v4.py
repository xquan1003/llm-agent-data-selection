"""v4 of the agent loop: what the agent can change, what the scripts measure, and how a plan carries over.

Why a v4: in v3 the agent could only pick whole theorems, while most of the weaknesses it found
were about kinds of decisions; rules that drew more CITE decisions improved their target but moved the model's
choice between move kinds (the NAMED INST/CITE seesaw), and the kind check then halved them. The checks compared a
slice with other decisions of the same model, with thresholds far below what uniform training itself swings in one
round. And nobody showed the agent where the score comes from: half of all draws go to SPLIT decisions, which the
model already gets right 98% of the time, while INST decisions carry about 70% of the score.

What changes:
1. Focus rules (decision level). Inside a drawn theorem, decisions whose human move matches a rule are drawn `mult`
   times as often (0.2 to 5). The trainer adds log(mult) to the logit of every candidate move that matches the
   rule (aifol_focus.py, logit adjustment), so the model's own probabilities keep the natural mix of move kinds:
   drawing CITE decisions three times as often teaches more about which lemma to cite, not that CITE is more often
   right. Conditions: origin, kind, goal_width, k_from_end, lemma_cites_all, lemma_synthetic.
2. Theorem rules as in v3 (weight_sql over the pool, a share of the draws), with the share given at submission.
3. Every check is against the uniform reference: the teammate's three uniform lines (w_uniform_s0/s1/s2, same
   recipe and schedule; s0 has the same start) scored on the same diagnosis decisions at the same round. The effect
   of a rule on its slice is (our change over the round) minus (the uniform lines' mean change over the same round),
   paired by decision, with an interval that adds the spread between the uniform seeds to the bootstrap over theorem
   groups. The overall score (mean over theorems of their mean nll) is checked the same way.
4. The agent sees the score broken down by origin group and move kind (share of the score, top1, nll, kind_nll and
   in-kind nll), next to the uniform lines at the same round and at round 8, and the share of training draws each
   cell gets under the plan (estimated on data/tables/pool_decisions.parquet).
"""
from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import db
import agent_tools as T
from common import DATA, TABLES

UNIFORM_REF = DATA / "uniform_ref"
UNIFORM_SEEDS = (0, 1, 2)
GROUPS = ("NAMED", "MEET", "BETA", "CLASS", "OTHER")
GROUP_SQL = "(case when origin in ('NAMED', 'MEET', 'BETA', 'CLASS') then origin else 'OTHER' end)"
KINDS = ("INST", "SPLIT", "CITE")
FOCUS_RANGES = ("goal_width", "k_from_end", "lemma_cites_all")
FOCUS_KEYS = ("origin", "kind") + FOCUS_RANGES + ("lemma_synthetic",)
POOL_DECISIONS = TABLES / "pool_decisions.parquet"
VERDICT_METRICS = ("rank", "nll", "top1", "top10", "kind_nll")


@dataclass
class V4Thresholds:
    mult_min: float = 0.2
    mult_max: float = 5.0
    max_focus: int = 6             # focus rules in a plan, carried-over ones included
    max_new_focus: int = 3         # new focus rules per round
    max_theorem: int = 4           # theorem rules in a plan
    max_new_theorem: int = 2
    max_rule_share: float = 0.20   # one new theorem rule
    max_rules_total: float = 0.60  # all theorem rules together
    min_uniform_share: float = 0.40
    # v4b: raised after v4_opus_s0 round 1, where SPLIT at 14% of draws lost 0.22 nll on SPLIT against uniform
    kind_floor: dict = field(default_factory=lambda: {"INST": 0.30, "SPLIT": 0.25, "CITE": 0.05})
    min_slice_decisions: int = 100  # a prediction slice on the confirm half
    min_slice_groups: int = 20
    # Effects against the uniform reference, in the metric's unit (better side): rank and nll and kind_nll in nats,
    # top1/top10 as a share of decisions. The interval adds the uniform seeds' spread to the bootstrap.
    effect_min: dict = field(default_factory=lambda: {"rank": 0.10, "nll": 0.10, "kind_nll": 0.10, "top1": 0.02,
                                                      "top10": 0.02})
    shrink_after_unclear: int = 2  # an unclear rule keeps its strength this many rounds, then shrinks
    min_mult_effect: float = 1.25  # a focus rule shrunk closer to 1 than this is dropped
    min_share: float = 0.05        # a theorem rule shrunk below this is dropped
    overall_harm: float = 0.03     # overall score worse than the uniform reference by this much (interval above 0)
    smoke_vram_gb: float = 24.0
    smoke_max_s_per_step: float = 4.5  # absolute: v3's relative limit refused rules over 1.4-2.0 s/step noise
    max_oom_skipped: int = 2


class Rejected(T.Rejected):
    pass


# ---- focus rules ---------------------------------------------------------------------------------------------

def known_origins() -> set[str]:
    con = db.connect()
    return {r[0] for r in db.rows(con, f"select distinct origin from '{TABLES / 'claims.parquet'}'")}


def _range(v, key: str) -> list:
    if v is None:
        return [None, None]
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise Rejected(f"{key} must be [low, high] (either may be null)")
    out = []
    for x in v:
        if x is None:
            out.append(None)
        else:
            x = float(x)
            if not math.isfinite(x):
                raise Rejected(f"{key}: bounds must be finite numbers or null")
            out.append(x)
    if out[0] is not None and out[1] is not None and out[0] > out[1]:
        raise Rejected(f"{key}: low > high")
    return out


def normalize_condition(sub: dict, origins: set[str] | None = None) -> dict:
    """The condition fields of a focus rule, checked and in one form: origin a sorted list or None, kind or None,
    ranges [low, high], lemma_synthetic True/False/None."""
    cond = {}
    o = sub.get("origin")
    if o:
        o = [o] if isinstance(o, str) else list(o)
        bad = [x for x in o if x not in (origins or known_origins())]
        if bad:
            raise Rejected(f"unknown origin {bad}; origins: {sorted(origins or known_origins())}")
        cond["origin"] = sorted(set(o))
    else:
        cond["origin"] = None
    k = sub.get("kind") or None
    if k is not None and k not in KINDS:
        raise Rejected(f"kind must be one of {KINDS} or null")
    cond["kind"] = k
    for key in FOCUS_RANGES:  # [low, high] or the tool's key_min / key_max fields
        v = sub.get(key)
        if v is None and (sub.get(key + "_min") is not None or sub.get(key + "_max") is not None):
            v = [sub.get(key + "_min"), sub.get(key + "_max")]
        cond[key] = _range(v, key)
    ls = sub.get("lemma_synthetic")
    cond["lemma_synthetic"] = None if ls is None else bool(ls)
    if cond["k_from_end"] != [None, None] and k == "CITE":
        raise Rejected("k_from_end exists for INST and SPLIT moves only")
    if (cond["lemma_cites_all"] != [None, None] or ls is not None) and k in ("INST", "SPLIT"):
        raise Rejected("lemma_cites_all and lemma_synthetic exist for CITE moves only")
    if not any(cond[x] not in (None, [None, None]) for x in FOCUS_KEYS):
        raise Rejected("a focus rule needs at least one condition")
    return cond


def condition_sql(cond: dict) -> str:
    """The condition over the columns diag and pool_decisions share. k_from_end implies an INST or SPLIT move and
    the lemma columns a CITE move, as in the trainer (diag stores -1 for a CITE's k_from_end)."""
    parts = []
    if cond.get("origin"):
        parts.append("origin in (" + ", ".join("'" + o.replace("'", "''") + "'" for o in cond["origin"]) + ")")
    if cond.get("kind"):
        parts.append(f"kind = '{cond['kind']}'")
    for key in FOCUS_RANGES:
        lo, hi = cond.get(key) or [None, None]
        if lo is None and hi is None:
            continue
        if key == "k_from_end" and not cond.get("kind"):
            parts.append("kind in ('INST', 'SPLIT')")
        if key == "lemma_cites_all" and not cond.get("kind"):
            parts.append("kind = 'CITE'")
        if lo is not None:
            parts.append(f"coalesce({key} >= {lo:g}, false)")
        if hi is not None:
            parts.append(f"coalesce({key} <= {hi:g}, false)")
    if cond.get("lemma_synthetic") is not None:
        if not cond.get("kind") and cond.get("lemma_cites_all") in (None, [None, None]):
            parts.append("kind = 'CITE'")
        parts.append(f"coalesce(lemma_synthetic = {str(cond['lemma_synthetic']).lower()}, false)")
    return " and ".join(parts) or "true"


def is_state_only(cond: dict) -> bool:
    """A rule on the goal only (origin, goal_width): the same offset for every candidate, so it shifts which goals
    are drawn inside a theorem but cannot change what the model believes about one."""
    return not cond.get("kind") and cond.get("k_from_end") in (None, [None, None]) and \
        cond.get("lemma_cites_all") in (None, [None, None]) and cond.get("lemma_synthetic") is None


def focus_json(rules: dict, path: Path) -> Path:
    """The trainer's --focus file for the focus rules of a plan (name -> plan entry)."""
    out = {"lemma_table": str(TABLES / "lemmas.parquet"), "rules": []}
    for name, r in rules.items():
        c = r["card"]["condition"]
        out["rules"].append({"name": name, "mult": float(r["mult"]), "adjust": bool(r["card"].get("adjust", True)),
                             **{k: c.get(k) for k in FOCUS_KEYS}})
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return path


# ---- the plan's draws ----------------------------------------------------------------------------------------

def pd_db() -> "db.duckdb.DuckDBPyConnection":
    """pool_decisions (a sample of every pool theorem's trainable decisions) for the plan estimates."""
    con = db.connect()
    db.run(con, f"create table pd as select part::varchar as part, claim, origin::varchar as origin, row, "
                f"kind::varchar as kind, goal_width, k_from_end, lemma_cites_all, lemma_synthetic, claim_usable, "
                f"n_drawn from '{POOL_DECISIONS}'")
    return con


class _PD:
    """pool_decisions of one connection as arrays, and each condition's matches, cached (plan_mix runs many times
    per round: every submission and preview)."""
    cache: dict = {}

    def __init__(self, con):
        rows = db.rows(con, f"select part, claim, {GROUP_SQL}, kind from pd order by part, claim, row")
        keys = [(r[0], r[1]) for r in rows]
        self.claim_keys = sorted(set(keys))
        index = {k: i for i, k in enumerate(self.claim_keys)}
        self.claim = np.array([index[k] for k in keys])
        cells = [(g, k) for g in GROUPS for k in KINDS]
        ci = {c: i for i, c in enumerate(cells)}
        self.cells = cells
        self.cell = np.array([ci[(r[2], r[3])] for r in rows])
        self.con = con
        self.matches: dict[str, np.ndarray] = {}

    @classmethod
    def of(cls, con) -> "_PD":
        if id(con) not in cls.cache or cls.cache[id(con)].con is not con:
            cls.cache[id(con)] = cls(con)
        return cls.cache[id(con)]

    def match(self, cond: dict) -> np.ndarray:
        sql = condition_sql(cond)
        if sql not in self.matches:
            self.matches[sql] = np.array([bool(r[0]) for r in db.rows(
                self.con, f"select coalesce(({sql}), false) from pd order by part, claim, row")])
        return self.matches[sql]

    def probs(self, claim_w: dict | None, rules: list[tuple[dict, float]]) -> np.ndarray:
        if claim_w is None:
            w = np.ones(len(self.claim_keys))
        else:
            w = np.array([claim_w.get(k, 0.0) for k in self.claim_keys])
        lm = np.zeros(len(self.claim))
        for c, m in rules:
            if m != 1.0:
                lm += math.log(m) * self.match(c)
        m = np.exp(lm)
        s = np.bincount(self.claim, weights=m, minlength=len(self.claim_keys))
        p = w[self.claim] * m / s[self.claim]
        return p / p.sum()


def plan_mix(con_pd, claim_w: dict | None, rules: list[tuple[dict, float]]) -> dict:
    """Estimated share of training draws by origin group and move kind for theorem weights claim_w ((part, claim)
    -> weight; None: uniform) and focus rules [(condition, mult)]. A sampled row of pd stands for its theorem's
    decisions: its draw probability is the theorem's weight times its multiplier over the sum of its theorem's
    sampled rows' multipliers. con_pd: a connection with table pd."""
    pd_ = _PD.of(con_pd)
    p = pd_.probs(claim_w, rules)
    v = np.bincount(pd_.cell, weights=p, minlength=len(pd_.cells))
    cells = {c: float(x) for c, x in zip(pd_.cells, v) if x > 0}
    by_kind = {k: sum(x for (g, kk), x in cells.items() if kk == k) for k in KINDS}
    by_group = {g: sum(x for (gg, k), x in cells.items() if gg == g) for g in GROUPS}
    return {"cells": cells, "by_kind": by_kind, "by_group": by_group}


def matched_share(con_pd, claim_w: dict | None, rules: list[tuple[dict, float]], cond: dict) -> float:
    """Share of the plan's draws whose decision matches cond (after the plan's own multipliers)."""
    pd_ = _PD.of(con_pd)
    return float(pd_.probs(claim_w, rules)[pd_.match(cond)].sum())


def mix_text(mixes: list[tuple[str, dict]]) -> str:
    """A table of draw shares by cell, one column per plan."""
    head = "origin group | kind | " + " | ".join(label for label, _ in mixes)
    lines = [head, "---|---|" + "---|" * len(mixes)]
    for g in GROUPS:
        for k in KINDS:
            lines.append(f"{g} | {k} | " + " | ".join(f"{m['cells'].get((g, k), 0) * 100:.1f}%" for _, m in mixes))
    for k in KINDS:
        lines.append(f"all | {k} | " + " | ".join(f"{m['by_kind'].get(k, 0) * 100:.1f}%" for _, m in mixes))
    return "\n".join(lines)


def claim_weights(con_pool, alloc: dict, theorem_rules: dict) -> dict:
    """(part, claim) -> weight (1.0 is what uniform sampling gives a theorem) for uniform_share plus each theorem
    rule's share of its weight_sql's draws."""
    keys = db.rows(con_pool, "select part, claim from pool order by part, claim")
    n = len(keys)
    mass = np.full(n, alloc["uniform_share"] / n)
    for name, share in alloc.get("rules", {}).items():
        if share > 0:
            m, _ = T.rule_mass(con_pool, theorem_rules[name]["weight_sql"])
            mass += share * m.sum(1)
    w = mass * n
    return {k: float(x) for k, x in zip(keys, w)}


def write_weights(path: Path, con_pool, claim_w: dict) -> dict:
    """part, claim, weight, origin for the trainer (--weights; origin is what focus rules on origin read)."""
    origin = {(p, c): o for p, c, o in db.rows(con_pool, "select part, claim, origin from pool")}
    w = np.array(list(claim_w.values()))
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("part\tclaim\tweight\torigin\n")
        for (p, c), x in claim_w.items():
            f.write(f"{p}\t{c}\t{x:.6g}\t{origin[(p, c)]}\n")
    return {"claims": len(w), "max_weight": float(w.max()), "min_weight": float(w.min()),
            "effective_claims": round(float(w.sum() ** 2 / (w ** 2).sum()))}


# ---- the uniform reference -----------------------------------------------------------------------------------

def uniform_tables(round_: int) -> list[str]:
    out = [UNIFORM_REF / f"w_uniform_s{s}" / f"round{round_}" / "diag.parquet" for s in UNIFORM_SEEDS]
    return [str(p) for p in out if p.exists()]


def uniform_select(round_: int) -> list[dict]:
    out = []
    for s in UNIFORM_SEEDS:
        p = UNIFORM_REF / f"w_uniform_s{s}" / f"round{round_}" / "select.json"
        if p.exists():
            out.append(json.loads(p.read_text()))
    return out


def _metric_expr(metric: str) -> str:
    return T.PER_DECISION[metric]


def _better(metric: str) -> float:
    """+1 when lower is better (an effect below 0 is an improvement), -1 when higher is better."""
    return 1.0 if metric in T.LOWER_IS_BETTER else -1.0


def vs_uniform(before: str, after: str, round_: int, slice_sql: str, metric: str, half: int | None = 1,
               boot: int = 2000, seed: int = 0) -> dict:
    """On the decisions of slice_sql (static diag columns, the confirm half by default): our change of the metric
    from `before` (round r-1) to `after` (round r) minus the uniform lines' mean change from round r-1 to r, paired
    by decision. `improvement` turns it so that positive is better whatever the metric. The 95% interval combines a
    bootstrap over theorem groups with the spread of the uniform seeds' changes (our own line is one seed too, so
    the seed variance counts (1 + 1/seeds) times). Also where the slice stands: ours after and the uniform lines'."""
    T.check_expression(slice_sql, T.DIAG_COLUMNS)
    u0, u1 = uniform_tables(round_ - 1), uniform_tables(round_)
    seeds = min(len(u0), len(u1))
    if seeds == 0:
        return {"slice_sql": slice_sql, "metric": metric, "effect": None, "why": f"no uniform tables for round {round_}"}
    e = _metric_expr(metric)
    con = db.connect()
    joins, cols = [], []
    for i in range(seeds):
        joins.append(f"join (select part, row, {e} as v from '{u0[i]}') ub{i} on ub{i}.part = b.part and ub{i}.row = b.row "
                     f"join (select part, row, {e} as v from '{u1[i]}') ua{i} on ua{i}.part = b.part and ua{i}.row = b.row")
        cols.append(f"ua{i}.v - ub{i}.v as du{i}, ua{i}.v as lu{i}")
    db.run(con, f"""create table pair as
        select b.*, a.v - b.v0 as d_ours, a.v as l_ours, {', '.join(cols)}
        from (select *, {e} as v0 from ({T.diag_view(before, half)})) b
             join (select part, row, {e} as v from '{after}') a on a.part = b.part and a.row = b.row
             {' '.join(joins)}""")
    dus = " + ".join(f"du{i}" for i in range(seeds))
    rows = db.rows(con, f"""select grp, count(*), sum(d_ours), sum(({dus}) / {seeds}), sum(l_ours),
                                   {', '.join(f'sum(du{i})' for i in range(seeds))},
                                   {', '.join(f'sum(lu{i})' for i in range(seeds))}
                            from pair where coalesce(({slice_sql}), false) group by grp""")
    out = {"slice_sql": slice_sql, "metric": metric, "round": round_, "uniform_seeds": seeds, "decisions": 0,
           "groups": len(rows), "effect": None}
    if not rows:
        out["why"] = "no decision of the slice is scored in every table"
        return out
    a = np.array([r[1:] for r in rows], dtype=float)
    n, d_ours, d_umean, l_ours = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    du = a[:, 4:4 + seeds]
    lu = a[:, 4 + seeds:4 + 2 * seeds]
    N = n.sum()
    eff = (d_ours.sum() - d_umean.sum()) / N
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), (boot, len(n)))
    bs = (d_ours[idx].sum(1) - d_umean[idx].sum(1)) / np.maximum(n[idx].sum(1), 1e-12)
    se_boot = float(bs.std())
    seed_means = du.sum(0) / N
    var_seed = float(seed_means.var(ddof=1)) if seeds > 1 else 0.0
    se = math.sqrt(se_boot ** 2 + var_seed * (1 + 1 / seeds))
    s = _better(metric)
    out.update({
        "decisions": int(N), "effect": float(eff), "ci95": [float(eff - 1.96 * se), float(eff + 1.96 * se)],
        "improvement": float(-s * eff), "improvement_ci95": sorted([float(-s * (eff - 1.96 * se)), float(-s * (eff + 1.96 * se))]),
        "ours_change": float(d_ours.sum() / N), "uniform_change": float(d_umean.sum() / N),
        "uniform_change_by_seed": [float(x) for x in seed_means], "se_bootstrap": se_boot, "sd_seed": math.sqrt(var_seed),
        "ours_after": float(l_ours.sum() / N), "uniform_after_by_seed": [float(x) for x in lu.sum(0) / N]})
    return out


def score_vs_uniform(before: str, after: str, round_: int, half: int | None = 1, boot: int = 2000,
                     seed: int = 0) -> dict:
    """The diagnosis score (mean over theorems of their mean nll, lower is better) and top1 over all decisions:
    where ours stands against the uniform lines at the same round, and our change over the round against theirs
    (as vs_uniform, per theorem, bootstrap over theorem groups plus the seeds' spread)."""
    u0, u1 = uniform_tables(round_ - 1), uniform_tables(round_)
    seeds = min(len(u0), len(u1))
    cond = "" if half is None else f"where half = {half}"
    con = db.connect()

    def claims(f: str, name: str) -> None:
        db.run(con, f"create table {name} as select part, claim, any_value(grp) grp, avg(nll) s, "
                    f"sum((rank = 0)::int) t1, count(*) n from '{f}' {cond} group by part, claim")

    claims(before, "ob")
    claims(after, "oa")
    for i in range(seeds):
        claims(u0[i], f"ub{i}")
        claims(u1[i], f"ua{i}")
    j = " ".join(f"join ub{i} using (part, claim) join ua{i} using (part, claim)" for i in range(seeds))
    sel = ", ".join(f"ua{i}.s - ub{i}.s, ua{i}.s, ua{i}.t1" for i in range(seeds))
    rows = db.rows(con, f"select ob.grp, oa.s - ob.s, oa.s, oa.t1, oa.n{', ' + sel if seeds else ''} "
                        f"from ob join oa using (part, claim) {j}")
    a = np.array([r[1:] for r in rows], dtype=float)
    grp = np.array([r[0] for r in rows])
    d_ours, s_ours, t_ours, n = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    out = {"round": round_, "theorems": len(rows), "decisions": int(n.sum()), "score": float(s_ours.mean()),
           "top1": float(t_ours.sum() / n.sum()), "uniform_seeds": seeds}
    if not seeds:
        return out
    du = a[:, 4::3][:, :seeds]
    su = a[:, 5::3][:, :seeds]
    tu = a[:, 6::3][:, :seeds]
    out["uniform_score_by_seed"] = [float(x) for x in su.mean(0)]
    out["uniform_top1_by_seed"] = [float(x) for x in tu.sum(0) / n.sum()]
    out["score_minus_uniform_mean"] = float(s_ours.mean() - su.mean())
    out["top1_minus_uniform_mean"] = float(out["top1"] - np.mean(out["uniform_top1_by_seed"]))
    # Our change over the round against the uniform lines' change, per theorem; bootstrap over groups.
    g_ids, inv = np.unique(grp, return_inverse=True)
    G = len(g_ids)
    sum_d = np.bincount(inv, weights=d_ours - du.mean(1), minlength=G)
    cnt = np.bincount(inv, minlength=G).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, (boot, G))
    bs = sum_d[idx].sum(1) / cnt[idx].sum(1)
    eff = float(sum_d.sum() / cnt.sum())
    var_seed = float(du.mean(0).var(ddof=1)) if seeds > 1 else 0.0
    se = math.sqrt(float(bs.std()) ** 2 + var_seed * (1 + 1 / seeds))
    out.update({"change": float(d_ours.mean()), "uniform_change_by_seed": [float(x) for x in du.mean(0)],
                "effect": eff, "ci95": [eff - 1.96 * se, eff + 1.96 * se]})
    return out


# ---- the score by cell ---------------------------------------------------------------------------------------

def cell_stats(table: str, half: int | None = 0) -> dict:
    """Per (origin group, move kind): decisions, share of the score (the per-theorem mean nll, summed over the cell's
    decisions, so that the cells add up to the score), top1, mean nll, kind_nll and in-kind nll."""
    cond = "" if half is None else f"where half = {half}"
    kn = T.PER_DECISION["kind_nll"]
    con = db.connect()
    rows = db.rows(con, f"""with t as (select *, {GROUP_SQL} g, count(*) over (partition by part, claim) nc
                                       from '{table}' {cond}),
                                 N as (select count(distinct (part, claim)) n from t)
                            select g, kind, count(*), sum(nll / nc) / any_value(N.n), avg((rank = 0)::double),
                                   avg(nll), avg({kn}), avg(nll - {kn})
                            from t, N group by all""")
    keys = ("decisions", "score_part", "top1", "nll", "kind_nll", "inkind_nll")
    return {(r[0], r[1]): dict(zip(keys, r[2:])) for r in rows}


def mean_stats(stats: list[dict]) -> dict:
    out = {}
    for key in set().union(*stats):
        vals = [s[key] for s in stats if key in s]
        out[key] = {f: float(np.mean([v[f] for v in vals])) for f in vals[0]}
    return out


def cell_text(columns: list[tuple[str, dict]], fields=("score_part", "top1", "kind_nll", "inkind_nll")) -> str:
    """One row per cell, one block of fields per model (label, cell_stats)."""
    head = "origin group | kind | decisions | " + " | ".join(f"{lab}: {f}" for lab, _ in columns for f in fields)
    lines = [head, "---|" * (3 + len(columns) * len(fields))]
    first = columns[0][1]
    totals = {lab: sum(v["score_part"] for v in st.values()) for lab, st in columns}
    for g in GROUPS:
        for k in KINDS:
            if (g, k) not in first:
                continue
            vals = []
            for _, st in columns:
                v = st.get((g, k))
                for f in fields:
                    vals.append("-" if v is None else (f"{v[f] * 100:.1f}%" if f == "top1" else f"{v[f]:.3f}"))
            lines.append(f"{g} | {k} | {int(first[(g, k)]['decisions'])} | " + " | ".join(vals))
    lines.append("total score | | | " + " | ".join(
        (f"{totals[lab]:.3f}" if f == "score_part" else "") for lab, _ in columns for f in fields))
    return "\n".join(lines)


def kind_side_effects(after: str, round_: int, half: int | None = 1, kind_margin: float = 0.25,
                      top1_margin: float = 0.02) -> dict:
    """Per cell, our kind_nll and top1 against the range of the three uniform lines at the same round (confirm half).
    A cell is flagged when ours is worse than the worst uniform seed by more than the margin: v3's threshold of
    0.10 kind_nll against the previous round was far below one round of uniform training's own swing (0.5-1.0)."""
    ours = cell_stats(after, half)
    us = [cell_stats(t, half) for t in uniform_tables(round_)]
    out, flagged = {}, []
    for key, v in ours.items():
        uk = [u[key]["kind_nll"] for u in us if key in u]
        ut = [u[key]["top1"] for u in us if key in u]
        if not uk:
            continue
        row = {"kind_nll": v["kind_nll"], "uniform_kind_nll": [min(uk), max(uk)], "top1": v["top1"],
               "uniform_top1": [min(ut), max(ut)], "decisions": int(v["decisions"])}
        row["flag"] = bool(v["kind_nll"] > max(uk) + kind_margin or v["top1"] < min(ut) - top1_margin)
        out[f"{key[0]} {key[1]}"] = row
        if row["flag"]:
            flagged.append(f"{key[0]} {key[1]}")
    return {"cells": out, "flagged": flagged, "kind_margin": kind_margin, "top1_margin": top1_margin}


def side_effects_text(se: dict) -> str:
    lines = ["cell | decisions | kind_nll ours | uniform range | top1 ours | uniform range | flag", "---|---|---|---|---|---|---"]
    for k, v in se["cells"].items():
        lines.append(f"{k} | {v['decisions']} | {v['kind_nll']:.3f} | {v['uniform_kind_nll'][0]:.3f}-"
                     f"{v['uniform_kind_nll'][1]:.3f} | {v['top1'] * 100:.1f}% | {v['uniform_top1'][0] * 100:.1f}-"
                     f"{v['uniform_top1'][1] * 100:.1f}% | {'WORSE' if v['flag'] else ''}")
    return "\n".join(lines)


# ---- verdicts and carry-over ---------------------------------------------------------------------------------

def verdict(eff: dict, at_least: float, th: V4Thresholds) -> tuple[str, str]:
    """A rule's prediction against the measured effect vs uniform. at_least > 0: the rule should improve its slice
    by at least that much (in the metric's unit, better side): effective when the improvement reaches th.effect_min
    with the interval above 0, harmful when the interval is below 0, else unclear. at_least <= 0: a rule that frees
    draws and accepts a loss of up to -at_least on its slice: harmful when the whole interval is below at_least,
    else ok."""
    if eff.get("effect") is None:
        return "unclear", eff.get("why", "nothing measured")
    m = eff["metric"]
    imp, (lo, hi) = eff["improvement"], eff["improvement_ci95"]
    txt = f"improvement vs uniform {imp:+.3f} [{lo:+.3f}, {hi:+.3f}] {m}"
    if at_least <= 0:
        if hi < at_least:
            return "harmful", f"lost more than the accepted {-at_least:g}: {txt}"
        return "ok", f"within the accepted loss of {-at_least:g}: {txt}"
    need = th.effect_min[m]
    if hi < 0:
        return "harmful", f"the slice got worse than under uniform training: {txt}"
    if imp >= need and lo > 0:
        return "effective", txt
    return "unclear", f"{txt} (effective needs {need} with the interval above 0)"


def overall_harmed(overall: dict | None, th: V4Thresholds) -> bool:
    """The line fell behind the uniform lines over the last round: its change of the diagnosis score was worse than
    theirs by at least th.overall_harm with the interval above 0, or its score is worse than every uniform seed's at
    this round and worse than their mean by at least th.overall_harm (the change's interval is wide early on, when
    the seeds started from different models)."""
    if not overall or overall.get("effect") is None:
        return False
    by_change = overall["effect"] >= th.overall_harm and overall["ci95"][0] > 0
    us = overall.get("uniform_score_by_seed") or []
    by_level = bool(us) and overall["score"] > max(us) and overall.get("score_minus_uniform_mean", 0) >= th.overall_harm
    return bool(by_change or by_level)


def shrink(entry: dict, th: V4Thresholds) -> dict | None:
    """One step weaker: a focus rule's multiplier halfway to 1 in log scale, a theorem rule's share halved; None when
    that leaves too little to measure."""
    e = dict(entry)
    if "mult" in e:
        m = math.sqrt(e["mult"])
        if max(m, 1 / m) < th.min_mult_effect:
            return None
        e["mult"] = m
    else:
        s = e["share"] / 2
        if s < th.min_share:
            return None
        e["share"] = s
    e["shrunk"] = e.get("shrunk", 0) + 1
    return e


def carry_over(plan: dict, checks: dict, overall: dict | None, th: V4Thresholds, round_: int) -> tuple[dict, dict]:
    """The next round's base plan from the plan that was trained and the checks of its rules. effective: confirmed,
    kept as is. ok (a rule that frees draws, within its accepted loss): kept. unclear: kept as is for
    th.shrink_after_unclear rounds in a row, then one step weaker. harmful: dropped. When the line fell behind the
    uniform reference (overall_harmed), every rule, confirmed ones included, is made one step weaker now: v4_opus_s0
    round 1 kept two rules that were effective on their own slices while their side effects on the choice between
    move kinds made the whole score worse than every uniform seed's."""
    overall_harm = overall_harmed(overall, th)
    base: dict = {"focus": {}, "theorem": {}}
    notes = {}
    for kind in ("focus", "theorem"):
        for name, e in (plan.get(kind) or {}).items():
            v = (checks.get(name) or {}).get("verdict", "unclear")
            e = dict(e)
            if v == "harmful":
                notes[name] = "dropped: harmful"
                continue
            if v == "effective":
                e.update(status="confirmed", unclear_streak=0)
                notes[name] = "confirmed"
            elif v == "ok":
                e.update(status="kept", unclear_streak=0)
                notes[name] = "kept (within its accepted loss)"
            else:
                e["unclear_streak"] = e.get("unclear_streak", 0) + 1
                if e["unclear_streak"] >= th.shrink_after_unclear:
                    e2 = shrink(e, th)
                    if e2 is None:
                        notes[name] = "dropped: unclear too long, too weak to shrink"
                        continue
                    e = dict(e2, unclear_streak=0)
                    notes[name] = "shrunk: unclear for several rounds"
                else:
                    notes[name] = "kept: unclear, one more round"
            if overall_harm:
                e2 = shrink(e, th)
                if e2 is None:
                    notes[name] = notes[name] + "; dropped: the overall score fell behind uniform"
                    continue
                e = e2
                notes[name] = notes[name] + "; shrunk: the overall score fell behind uniform"
            base[kind][name] = e
    return base, {"rules": notes, "overall_harm": overall_harm}


def plan_summary(plan: dict) -> dict:
    out = {}
    for name, e in (plan.get("focus") or {}).items():
        out[name] = {"type": "focus", "mult": round(e["mult"], 3), "adjust": e["card"].get("adjust", True),
                     "status": e.get("status"), "since": e.get("since"), "condition": e["card"]["condition_sql"]}
    for name, e in (plan.get("theorem") or {}).items():
        out[name] = {"type": "theorem", "share": round(e["share"], 3), "status": e.get("status"),
                     "since": e.get("since"), "weight_sql": e["card"]["weight_sql"]}
    return out


def plan_rules(plan: dict) -> list[tuple[dict, float]]:
    return [(e["card"]["condition"], float(e["mult"])) for e in (plan.get("focus") or {}).values()]


# ---- what training drew, and the uniform lines' history -----------------------------------------------------

def actual_mix(samples_parquet: str) -> dict:
    """The share of a training run's draws by origin group and move kind (its samples.parquet)."""
    con = db.connect()
    rows = db.rows(con, f"""select {GROUP_SQL.replace('origin', 'c.origin')} g,
                                   case s.move when 1 then 'INST' when 2 then 'CITE' when 4 then 'SPLIT' end k, count(*)
                            from '{samples_parquet}' s join '{TABLES / 'claims.parquet'}' c using (part, claim)
                            group by all""")
    tot = sum(r[2] for r in rows) or 1
    cells = {(g, k): n / tot for g, k, n in rows}
    return {"cells": cells, "by_kind": {k: sum(v for (g, kk), v in cells.items() if kk == k) for k in KINDS},
            "by_group": {g: sum(v for (gg, k), v in cells.items() if gg == g) for g in GROUPS}, "draws": tot}


def uniform_history_db() -> "db.duckdb.DuckDBPyConnection":
    """Every uniform line's evaluation, rounds 0-8, discover half, for uniform_history."""
    con = db.connect()
    first = True
    for s in UNIFORM_SEEDS:
        for r in range(9):
            f = UNIFORM_REF / f"w_uniform_s{s}" / f"round{r}" / "diag.parquet"
            if not f.exists():
                continue
            sel = f"select {s} as seed, {r} as round, * from ({T.diag_view(str(f), 0)})"
            db.run(con, f"create table uh as {sel}" if first else f"insert into uh {sel}")
            first = False
    return con


def uniform_history(con_u, where: str) -> str:
    try:
        T.check_expression(where, T.DIAG_COLUMNS)
        rows = db.rows(con_u, f"""with s as (select round, seed, count(*) n, avg(ln(1 + rank_in_kind)) rk,
                                                    avg(top1::double) t1, avg(nll) nl, avg({T.PER_DECISION['kind_nll']}) kn
                                             from uh where coalesce(({where}), false) group by round, seed)
                                  select round, avg(n), avg(rk), min(rk), max(rk), avg(t1), min(t1), max(t1), avg(nl),
                                         min(nl), max(nl), avg(kn) from s group by round order by round""")
    except (T.Rejected, db.Error) as e:
        return f"ERROR: {str(e)[:300]}"
    if not rows:
        return "no decision matches"
    lines = ["round | decisions | rank mean (min-max over seeds) | top1 mean (min-max) | nll mean (min-max) | kind_nll mean"]
    for r in rows:
        lines.append(f"{r[0]} | {int(r[1])} | {r[2]:.3f} ({r[3]:.3f}-{r[4]:.3f}) | {r[5]:.3f} ({r[6]:.3f}-{r[7]:.3f}) | "
                     f"{r[8]:.3f} ({r[9]:.3f}-{r[10]:.3f}) | {r[11]:.3f}")
    return "\n".join(lines)


def select_compare(select: dict | None, round_: int) -> dict:
    """The selection set's score and top1 (all decisions, NAMED decisions) for ours and the uniform lines."""
    def hits(s: dict) -> dict:
        out = {"score": s.get("score"), "score_named": s.get("score_named")}
        for key, rows in (("top1_all", s["by_kind"]), ("top1_named", s["by_kind_named"])):
            n = sum(x["n"] for x in rows)
            out[key] = sum(x["top1"] * x["n"] for x in rows) / n if n else None
        return out
    us = [hits(s) for s in uniform_select(round_)]
    out = {"uniform": us}
    if select:
        out["ours"] = hits(select)
        if us:
            out["ours_minus_uniform_mean"] = {k: out["ours"][k] - float(np.mean([u[k] for u in us]))
                                              for k in out["ours"] if out["ours"][k] is not None}
    return out
