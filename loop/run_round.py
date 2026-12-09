"""One round of the loop: train, evaluate, check the rules the round trained with, then the agent's three stages.

    python loop/run_round.py --run runs/loopA --round 0 --llm scripted --m0 runs/m0_v03_s0/model.pt
    python loop/run_round.py --run runs/loopA --round 1 --llm anthropic --model claude-opus-5-5
    python loop/run_round.py --run runs/v2 --round 1 --fork runs/haiku_s0:1 --llm anthropic   # reuse another run

Round r writes runs/<run>/round<r>/:
  train/            the round's training run (model.pt, log.jsonl, samples.parquet); round 0 may reuse --m0
  eval/diag.parquet one row per scored decision of the diagnosis sample (evaluate.py)
  eval/select.json  the selection set's totals only; its per-decision table is deleted after it is summarised
  stage_a.json, stage_b.json, stage_c.json   transcripts of the agent's tool calls
  cards.json        weaknesses, new rules, smoke tests, pilots and the allocation the checks accepted
  smoke/<rule>/     the smoke test of each new rule (log only; its model is deleted)
  weights.tsv.gz    part, claim, weight (and per-kind multipliers) for the next round's training
and appends the round to runs/<run>/ledger.json.

The plan: after a round has trained, a script checks every rule it trained with
(agent_tools.paired_effect and verdict_*), and agent_tools.carry_over keeps the rules that work, with their
shares, for the next round: the "base plan". The agent adds at most a few new rules on top of it, each with a
capped share and no pilot gate; the next round's training is their test. Scripts decide everything that is
measured: the agent only submits conditions, expressions and shares.
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

import common
import db
from common import PYTHON, ROOT, SAMPLES, TABLES, TRACES, train_env
import agent_tools as T
import eval_parallel as EP
from agent_core import (DIAG_GLOSSARY, KIND_WEIGHTS_OFF, KIND_WEIGHTS_ON, MODEL, PILOT_TEXT, POOL_GLOSSARY, STAGE_A,
                        STAGE_B, STAGE_C, ScriptedClient,
                        api_options, cost_usd, make_client, run_agent)

RECIPE = ["--recency", "--inst-context", "--sampled-softmax"]  # mentor's v0.3


def sh(cmd: list, log: Path) -> None:
    with log.open("w") as f:
        subprocess.run([str(c) for c in cmd], cwd=ROOT, env=train_env(), stdout=f, stderr=subprocess.STDOUT, check=True)


def train(out: Path, steps: int, init: Path | None, weights: Path | None, horizon: int, offset: int, seed: int,
          save_every: int = 0, log_every: int = 50) -> Path:
    cmd = [PYTHON, "-u", "-m", "aifol.train.supervised", "--traces", TRACES, "--run", out, "--steps", steps,
           "--seed", seed, "--eval", "FOL", "--eval-every", steps, "--log-every", log_every, "--cache", common.CACHE,
           "--schedule-steps", horizon, "--schedule-offset", offset, *RECIPE]
    if init:
        cmd += ["--init", init]
    if weights:
        cmd += ["--weights", weights]
    if save_every:
        cmd += ["--save-every", save_every]
    if finished(out, steps):  # a rerun after a later step failed: keep the finished training
        return out / "model.pt"
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("log.jsonl", "eval.jsonl"):  # supervised.py appends to these
        (out / stale).unlink(missing_ok=True)
    sh(cmd, out / "run.out")
    return out / "model.pt"


def m0_schedule(ckpt: Path) -> dict:
    """The lr schedule a checkpoint was trained on, from the args saved in it (read in a child process, so that
    this process does not load torch). horizon = schedule_steps, or steps when that is 0."""
    code = ("import json, sys; from aifol.model.policy import load_checkpoint; ck = load_checkpoint(sys.argv[1]); "
            "a = ck.get('args') or {}; print(json.dumps({k: str(a.get(k)) for k in "
            "('steps', 'schedule_steps', 'schedule_offset', 'seed', 'lr', 'warmup', 'weights')}))")
    out = subprocess.run([str(PYTHON), "-c", code, str(ckpt)], cwd=ROOT, env=train_env(), capture_output=True,
                         text=True, check=True).stdout.strip().splitlines()[-1]
    a = json.loads(out)
    num = lambda k: int(float(a[k])) if a.get(k) not in (None, "None", "") else 0
    return {"steps": num("steps"), "horizon": num("schedule_steps") or num("steps"), "offset": num("schedule_offset"),
            "seed": a.get("seed"), "lr": a.get("lr"), "warmup": a.get("warmup"), "weights": a.get("weights")}


def finished(out: Path, steps: int) -> bool:
    log = out / "eval.jsonl"  # supervised.py evaluates and saves at the last step, whatever --log-every is
    if not (out / "model.pt").exists() or not log.exists():
        return False
    lines = log.read_text().strip().splitlines()
    return bool(lines) and json.loads(lines[-1]).get("step") == steps


EVAL_PROCS = 2  # evaluate.py processes at once (eval_parallel.py); 1 = one process.
# With the memory savings in evaluate.py one process peaks at about 8.5 GB; eval_parallel starts the second only while there is room for it


def evaluate(ckpt: Path, sample: Path, out: Path, where: str = "", procs: int | None = None) -> Path:
    procs = EVAL_PROCS if procs is None else procs
    out.parent.mkdir(parents=True, exist_ok=True)
    if procs > 1:
        return EP.run(ckpt, sample, out, where, procs=procs)
    cmd = [PYTHON, "-u", str(ROOT / "loop" / "evaluate.py"), "--ckpt", ckpt, "--sample", sample, "--out", out]
    if where:
        cmd += ["--where", where]
    sh(cmd, out.with_suffix(".log"))
    return out


def wait_for_hold(run: Path, poll: float = 30) -> None:
    """Waits while <run>/HOLD exists, so that a person can use the machine between two rounds of a line."""
    hold = run / "HOLD"
    if not hold.exists():
        return
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} waiting: {hold} exists; delete it to start this round", flush=True)
    while hold.exists():
        time.sleep(poll)
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {hold} removed, starting", flush=True)


def overview(parquet: Path, half: int | None = None) -> dict:
    """Totals of an evaluation table: per move kind, and for hand-written theorems alone."""
    con = db.connect()
    cond = "" if half is None else f"where half = {half}"
    q = f"""select {{key}}, count(*) n, avg((rank = 0)::double) top1, avg((rank < 10)::double) top10,
                   median(rank) median_rank, avg(nll) nll, avg(ln(1 + rank_in_kind)) rank
            from '{parquet}' {cond} group by 1 order by 1"""
    keys = ("kind", "n", "top1", "top10", "median_rank", "nll", "rank")
    out = {"by_kind": [dict(zip(keys, r)) for r in db.rows(con, q.format(key="kind"))],
           "by_kind_named": [dict(zip(keys, r)) for r in db.rows(con,
               q.format(key="kind").replace("group by", ("and" if cond else "where") + " origin = 'NAMED' group by"))]}
    # One number per set: the mean over theorems of their mean nll (every theorem counts once).
    s = f"select avg(m), count(*) from (select avg(nll) m from '{parquet}' {{c}} group by part, claim)"
    out["score"], out["claims"] = db.one(con, s.format(c=cond))
    out["score_named"], out["claims_named"] = db.one(con,
        s.format(c=(cond + " and " if cond else "where ") + "origin = 'NAMED'"))
    return out


def table_text(rows: list[dict]) -> str:
    if not rows:
        return "(none)"
    keys = list(rows[0])
    return "\n".join([" | ".join(keys)] + [" | ".join(T._fmt(r[k]) for k in keys) for r in rows])


def show_examples(con_full, where: str, n: int) -> str:
    """A few decisions as text: the goal, the human move, the model's rank."""
    from aifol.data.traces import Trace
    try:
        T.check_expression(where, T.DIAG_COLUMNS | T.MODEL_COLUMNS)
        rows = db.rows(con_full, f"select part, claim, row, step, kind, rank, nll, n_cand, lemma from diag "
                                 f"where ({where}) order by hash(row) limit {min(int(n or 3), 5)}")
    except (T.Rejected, db.Error, ValueError, TypeError) as e:
        return f"ERROR: {str(e)[:300]}"
    out = []
    for part, claim, row, step, kind, rank, nll, n_cand, lemma in rows:
        t = Trace.open(TRACES / part)
        d = t.decisions.slice(row, 1).to_pylist()[0]
        goal = d["goal"]
        shown = list(enumerate(goal)) if len(goal) <= 14 else list(enumerate(goal))[:4] + [(-1, None)] + list(enumerate(goal))[-9:]
        lines = [f"[{origin_of(con_full, part, claim)}] decision {step} of a proof in {part}; goal has {len(goal)} "
                 f"formulas; the model ranked the human move {rank} (0 is best) of {n_cand}, nll {nll:.2f}"]
        for i, f in shown:
            lines.append("   ..." if f is None else f"   {i}: {t.show(f)[:170]}")
        if kind == "INST":
            lines.append(f"   human move: INST formula {d['k']} with " + ("a fresh variable" if d["v"] == d["nv"] else f"v{d['v']}"))
        elif kind == "SPLIT":
            lines.append(f"   human move: SPLIT formula {d['k']}")
        else:
            st = t.lemmas["statement"][d["lemma"]].as_py()
            lines.append(f"   human move: CITE {'a schema instance' if lemma == 'schema instance' else 'a lemma'}: {t.show(st)[:220]}")
        out.append("\n".join(lines))
    return "\n\n".join(out) or "no decision matches"


def origin_of(con, part, claim) -> str:
    return db.scalar(con, "select origin from diag where part = ? and claim = ? limit 1", [part, claim])


def write_weights(path: Path, con_pool, alloc: dict, rules: dict) -> dict:
    """Mixes uniform sampling and each rule's draws by the allocation's shares (`rules`: name -> card).

    Columns part, claim, weight: claims are drawn in proportion to weight (1.0 is what uniform sampling gives a
    claim). When a rule has kind_weights, also m_inst, m_split, m_cite: inside a claim the patched trainer draws a
    decision in proportion to its kind's multiplier (1 everywhere is uniform within the claim). Both are set so
    that every decision gets exactly the probability the mixture gives it."""
    keys = db.rows(con_pool, "select part, claim from pool order by part, claim")
    a = np.array(db.rows(con_pool, "select n_inst, n_split, n_cite, usable, (origin = 'NAMED')::int "
                                   "from pool order by part, claim"), dtype=float)
    counts, usable, named = a[:, :3], a[:, 3], a[:, 4] > 0
    mass = alloc["uniform_share"] / len(keys) * counts / usable[:, None]  # [claim, kind]: share of all draws
    full = mass.copy()  # the draws that keep each claim's natural mix of move kinds (trained with the full loss)
    for origin, share in (alloc.get("repair") or {}).items():  # uniform sampling inside one origin
        sel = named if origin == "NAMED" else ~named
        rep = np.zeros_like(mass)
        rep[sel] = share / sel.sum() * counts[sel] / usable[sel, None]
        mass += rep
        full += rep
    by_kind = False
    for name, share in alloc["rules"].items():
        card = rules[name]
        m, n = T.rule_mass(con_pool, card["weight_sql"], card.get("kind_weights"))
        mass += share * m
        full += share * m * T.neutral_fraction(n, card.get("kind_weights"))
        by_kind |= bool(card.get("kind_weights"))
    claim_mass = mass.sum(1)
    w = claim_mass * len(keys)
    with np.errstate(divide="ignore", invalid="ignore"):
        mult = np.where(counts > 0, (mass / counts) / (claim_mass / usable)[:, None], 1.0)
        frac = np.clip(np.where(mass > 0, full / mass, 1.0), 0.0, 1.0)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("part\tclaim\tweight" + ("\tm_inst\tm_split\tm_cite\tf_inst\tf_split\tf_cite" if by_kind else "") + "\n")
        for i, ((p, c), x) in enumerate(zip(keys, w)):
            f.write(f"{p}\t{c}\t{x:.6g}" + ("".join(f"\t{v:.6g}" for v in [*mult[i], *frac[i]]) if by_kind else "")
                    + "\n")
    return {"claims": len(keys), "max_weight": float(w.max()), "min_weight": float(w.min()),
            "effective_claims": round(float(w.sum() ** 2 / (w ** 2).sum())), "kind_multipliers": by_kind,
            "draws_by_kind": {k: round(float(mass[:, i].sum()), 4) for i, k in enumerate(T.KINDS)},
            "named_draws_by_kind": {k: round(float(mass[named, i].sum()), 4) for i, k in enumerate(T.KINDS)},
            "full_loss_share": round(float(full.sum() / mass.sum()), 4),
            "named_full_loss_share": round(float(full[named].sum() / max(mass[named].sum(), 1e-12)), 4),
            "named_full_loss_by_kind": {k: round(float(full[named, i].sum()), 4) for i, k in enumerate(T.KINDS)},
            "repair": alloc.get("repair") or {}}


def refusal(e: Exception, inp: dict) -> str:
    """The reason sent back to the agent. A KeyError means a required field is missing from the tool call,
    which the agent cannot tell from the bare key name."""
    if isinstance(e, KeyError):
        return (f"the submission has no field {e}; fields received: {sorted(inp)}. Give each field as its own "
                f"parameter of the tool call (check that no field ended up inside another field's text).")
    return str(e)


def plan_of(e: dict) -> dict:
    """The rules a round's plan trained the next round with: name -> {card, share, status, ...}. Ledgers from
    before the plan existed have only the allocation and the round's own rules; those count as rules on trial."""
    if "plan" in e:
        return e["plan"]
    out = {}
    for name, share in ((e.get("allocation") or {}).get("rules") or {}).items():
        if share > 0 and name in e.get("rules", {}):
            out[name] = {"card": e["rules"][name], "share": share, "status": "trial", "since": e["round"],
                         "unclear_streak": 0}
    return out


def plan_summary(plan: dict) -> dict:
    return {k: {"status": r["status"], "share": round(r["share"], 4), "since": r.get("since"),
                "weakness": r["card"].get("weakness"), "weight_sql": r["card"]["weight_sql"],
                "kind_weights": r["card"].get("kind_weights"), "slice_sql": r["card"]["prediction"]["slice_sql"],
                "confidence": r["card"].get("confidence"),
                "hypothesis": r["card"].get("hypothesis", "")} for k, r in plan.items()}


def check_summary(checks: dict) -> dict:
    return {k: {"status": c["status"], "verdict": c["verdict"], "why": c["why"]} for k, c in checks.items()}


def kind_text(entry: dict, th: T.Thresholds) -> str:
    """The kind check for the agent: against the previous round's model and against the round-0 model."""
    if "kind_check" not in entry:
        return "Kind check: none yet (round 0)."
    out = [T.kind_check_text(entry["kind_check"], "Kind check, previous round's model -> this round's")]
    if entry.get("kind_check_m0") is not entry.get("kind_check") and entry.get("kind_check_m0"):
        out.append(T.kind_check_text(entry["kind_check_m0"], "Kind check, round-0 model -> this round's"))
    out.append("Repair in the next round's plan: " + (", ".join(entry["repair"]) if entry.get("repair") else "none")
               + f" (a cell is harmed when top1 fell by at least {th.kind_top1_drop} or kind_nll rose by at least "
                 f"{th.kind_nll_rise}, the interval excluding 0)")
    return "\n\n".join(out)


def history_of(earlier: list[dict], entry: dict) -> list[dict]:
    """What the agent is told about earlier rounds: what it found, what each round's plan trained with, what the
    script's checks said about each rule, the pilots, and this round's checks."""
    out = []
    for r in earlier:
        out.append({
            "round": r["round"],
            "overview_discover_named": r.get("diag_discover", {}).get("by_kind_named"),
            "weaknesses": {k: {"where_sql": v["where_sql"], "metric": v["metric"],
                               "confirm_slice": v["confirm"]["slice"]["value"], "confirm_gap": v["confirm"]["gap"]}
                           for k, v in r.get("weaknesses", {}).items()},
            "rules": {k: {"weakness": v["weakness"], "hypothesis": v["hypothesis"], "weight_sql": v["weight_sql"],
                          "kind_weights": v.get("kind_weights"), "prediction": v["prediction"]}
                      for k, v in r.get("rules", {}).items()},
            "pilots": {k: {lab: p.get(lab) for lab in ("before", "rule", "uniform", "paired")}
                       for k, p in r.get("pilots", {}).items()},
            "checks_of_the_rules_it_trained_with": check_summary(r.get("checks", {})),
            "kind_check_harmed": (r.get("kind_check") or {}).get("harmed"),
            "repair_draws_in_its_plan": (r.get("allocation") or {}).get("repair"),
            "plan_for_the_next_round": plan_summary(plan_of(r)) if r.get("allocation") else None,
        })
    if earlier:
        cal = entry.get("calibration")
        out.append({"check_at_the_start_of_this_round": {"rules": check_summary(entry.get("checks", {})),
                                                         "carried_over": entry.get("carry_over"),
                                                         "confidence_record": {k: v for k, v in cal.items() if k != "records"}
                                                         if cal else None,
                                                         "predictions": entry.get("predictions"),
                                                         "rollback": entry.get("rollback")}})
    return out


def pilot_sets(con_full, p: dict, n_parts: int, n_rows: int) -> tuple[dict, str, int]:
    """The discover-half decisions a pilot scores: from the n_parts parts with most target decisions, at most
    n_rows of the target slice, as many others, and as many of the guard slice if the prediction has one.
    Returns {set: (condition, metric)}, the condition for all of them together, and the number of parts."""
    T.check_expression(p["slice_sql"], T.DIAG_COLUMNS)
    tgt = db.rows(con_full, f"select part, count(*) n from diag where ({p['slice_sql']}) group by 1 "
                            f"order by 2 desc limit {n_parts}")
    if not tgt:
        raise ValueError("the prediction's slice has no decision on the discover half")
    parts = ", ".join("'" + x[0].replace("'", "''") + "'" for x in tgt)

    def pick(cond: str) -> str:
        rows = db.rows(con_full, f"select part, row from diag where ({cond}) and part in ({parts}) "
                                 f"order by hash(row) limit {n_rows}")
        return " or ".join(f"(part = '{pt}' and row in ({', '.join(str(r) for q, r in rows if q == pt)}))"
                           for pt in sorted({q for q, _ in rows})) or "false"

    sets = {"target": (pick(p["slice_sql"]), p["metric"]), "rest": (pick(f"not ({p['slice_sql']})"), p["metric"])}
    g = p.get("guard")
    if g:
        T.check_expression(g["slice_sql"], T.DIAG_COLUMNS)
        sets["guard"] = (pick(g["slice_sql"]), g["metric"])
    return sets, " or ".join(f"({c})" for c, _ in sets.values()), len(tgt)


def pilot_measure(con, sets: dict) -> dict:
    return {k: T.metric_on(con, c, m) for k, (c, m) in sets.items()}


def save_ledger(ledger_file: Path, ledger: dict, entry: dict) -> None:
    """Written after every step, so a failure later in the round keeps what was already measured."""
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] != entry["round"]] + [entry]
    ledger_file.write_text(json.dumps(ledger, indent=1, ensure_ascii=False), encoding="utf-8")


def train_dir_of(r: dict, run: Path) -> Path:
    """The folder of the training run that made a round's model (older ledgers did not record it)."""
    t = r.get("train", {})
    if t.get("dir"):
        return Path(t["dir"])
    if t.get("reused"):
        return Path(t["reused"]).parent
    return Path(r.get("run_dir", run)) / f"round{r['round']}" / "train"


def draw_mix(files: list[tuple[str, str]]) -> str:
    """Per training run, the share of draws by origin and move kind, as text for the agent."""
    con = db.connect()
    lines = ["training | NAMED INST | NAMED SPLIT | NAMED CITE | helper INST | helper SPLIT | helper CITE | draws"]
    for label, f in files:
        rows = dict(((r[0], r[1]), r[2]) for r in db.rows(con, f"""
            select c.origin = 'NAMED', s.move, count(*) from '{f}' s join '{TABLES / 'claims.parquet'}' c
            using (part, claim) group by 1, 2"""))
        n = sum(rows.values()) or 1
        cells = [f"{rows.get((nm, mv), 0) / n:.2%}" for nm in (True, False) for mv in (1, 4, 2)]
        lines.append(" | ".join([label, *cells, str(n)]))
    return "\n".join(lines)


def plan_text(plan: dict, checks: dict) -> str:
    if not plan:
        return "(empty: the next round is uniform unless new rules are added)"
    out = []
    for k, r in plan.items():
        c = checks.get(k)
        out.append(f"- {k} ({r['status']}, share {r['share']:.3f}, since round {r.get('since')}, confidence given "
                   f"{r['card'].get('confidence')}): weight_sql "
                   f"{r['card']['weight_sql']!r}, kind_weights {r['card'].get('kind_weights')}, prediction slice "
                   f"{r['card']['prediction']['slice_sql']!r}" + (f"; last check: {c['verdict']} ({c['why']})" if c else ""))
    return "\n".join(out)


def check_rule_round(r: dict, prev: dict, after: str, rollback: bool, th: T.Thresholds,
                     kind: dict | None = None) -> dict:
    """The script's check of one rule the round trained with, and of the agent's own forecast for it. The effect
    and the guard are measured in their own metrics; `kind` is the round's kind check."""
    p = r["card"]["prediction"]
    before = prev["diag_table"]
    eff = T.paired_effect(before, after, p["slice_sql"], metric=p["metric"])
    g = p.get("guard")
    guard = T.slice_change(before, after, g["slice_sql"], metric=g["metric"]) if g else None
    kind_harm = None
    hit = [o for o in (kind or {}).get("harmed_origins", []) if T.rule_reaches(r["card"], o)]
    if hit:
        kind_harm = ("the kind check found the choice between move kinds worse ("
                     + "; ".join(x for x in kind["harmed"] if x.split()[0] in hit)
                     + "), where this rule's draws are trained with the loss over all moves")
    since = None
    if r["status"] == "confirmed":
        since = T.paired_effect(r["confirmed_diag"], after, p["slice_sql"], metric=p["metric"])
        verdict, why = T.verdict_confirmed(since, guard, th, kind_harm)
    else:
        verdict, why = T.verdict_new(eff, guard, rollback, th, kind_harm)
    # The agent's forecast, kept for the record: the verdict above decides, not the forecast.
    if p["metric"] in ("rank", "kind_nll"):
        n = eff["target"]["decisions"]
        fc = {"before": {"value": eff["target"]["before"], "decisions": n},
              "measured": {"value": eff["target"]["after"], "decisions": n},
              "held": bool(eff["effect"] is not None and -eff["effect"] >= p["at_least"])}
    else:
        con_b, con_a = T.confirm_db(str(before)), T.confirm_db(str(after))
        got = T.metric_on(con_a, p["slice_sql"], p["metric"])
        fc = {"before": T.metric_on(con_b, p["slice_sql"], p["metric"]), "measured": got,
              "held": bool(got["value"] is not None and got["value"] >= p["at_least"])}
    fc.update(share=r["share"], slice_sql=p["slice_sql"], metric=p["metric"], predicted_at_least=p["at_least"],
              effect=eff["effect"], ci95=eff["ci95"])
    if g:
        bad, _ = T.worse(guard, g["metric"], "change")  # how much worse the guard slice got, in its metric
        fc["guard"] = {**g, "change": guard["change"], "held": bool(bad is None or bad <= g["max_drop"])}
    return {"status": r["status"], "share": r["share"], "verdict": verdict, "why": why, "effect": eff,
            "since_confirmed": since, "guard": guard, "forecast": fc, "confidence": r["card"].get("confidence"),
            "first_check": r["status"] == "trial" and r.get("since") == prev["round"]}


def first_check_records(rounds: list[dict]) -> list[dict]:
    """For the agent's calibration record: every new rule's first check, with the confidence it was given."""
    return [{"rule": k, "round": x["round"], "confidence": c.get("confidence"), "verdict": c["verdict"],
             "effective": c["verdict"] == "effective"}
            for x in rounds for k, c in (x.get("checks") or {}).items() if c.get("first_check")]


def train_log_stats(train_dir: Path) -> dict:
    """Median seconds per step, the largest GPU peak and the batches skipped for lack of GPU memory. Skipped
    batches are counted from run.out, where the trainer prints each one: a run whose every batch was skipped
    writes no log record at all."""
    f = train_dir / "log.jsonl"
    out = train_dir / "run.out"
    oom = sum('"skipped": "out of memory"' in x for x in out.read_text(errors="replace").splitlines()) \
        if out.exists() else 0
    if not f.exists() and not out.exists():
        return {}
    recs = [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
    sps = [x["s_per_step"] for x in recs if "s_per_step" in x]
    return {"s_per_step": float(np.median(sps)) if sps else None,
            "gpu_peak_gb": max((x.get("gpu_peak_gb", 0) for x in recs), default=None),
            "oom_skipped": max(oom, max((x.get("oom_skipped", 0) for x in recs), default=0)),
            "records": len(sps)}


def smoke_verdict(res: dict, baseline: dict, th: T.Thresholds) -> str | None:
    """Why a smoke test fails, or None when it passes."""
    if res.get("oom_skipped"):
        return f"{res['oom_skipped']} of {res.get('steps')} batches ran out of GPU memory and were skipped"
    if not res.get("records"):
        return "no training step was measured (see the smoke test's run.out)"
    if (res.get("gpu_peak_gb") or 0) > th.smoke_vram_gb:
        return f"GPU memory peaked at {res['gpu_peak_gb']} GB (limit {th.smoke_vram_gb:.0f} GB)"
    if baseline.get("s_per_step") and res.get("s_per_step") and res["s_per_step"] > th.smoke_slowdown * baseline["s_per_step"]:
        return (f"{res['s_per_step']:.2f} s per step against {baseline['s_per_step']:.2f} s in the last round "
                f"(limit {th.smoke_slowdown}x)")
    return None


def smoke_test(out: Path, con_pool, name: str, card: dict, init: Path, horizon: int, offset: int, seed: int,
               steps: int, baseline: dict, th: T.Thresholds) -> dict:
    """A few training steps with the rule at 70% (30% uniform): does it fit in memory, and how fast does it run?"""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    w = out / "weights.tsv.gz"
    write_weights(w, con_pool, {"uniform_share": th.min_uniform_share, "rules": {name: 1 - th.min_uniform_share}},
                  {name: card})
    t0 = time.time()
    try:
        train(out / "train", steps, init, w, horizon, offset, seed, log_every=max(1, steps // 3))
        res = train_log_stats(out / "train")
        failed = None
    except subprocess.CalledProcessError:
        res, failed = {}, "the training process failed (see its run.out)"
    for f in (out / "train").glob("model*.pt"):  # only the measurements are kept
        f.unlink()
    res.update(steps=steps, seconds=round(time.time() - t0), baseline_s_per_step=baseline.get("s_per_step"))
    why = failed or smoke_verdict(res, baseline, th)
    res.update(ok=why is None, why=why)
    (out / "smoke.json").write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    global EVAL_PROCS  # set from --eval-procs; evaluate() reads it
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--llm", default="scripted", choices=["scripted", "anthropic", "gemini", "none"])
    ap.add_argument("--model", default="", help=f"LLM model id (default: {MODEL}, or gemini-3.6-flash for --llm gemini)")
    ap.add_argument("--model-a", default="", help="model for stage A only (default: --model)")
    ap.add_argument("--model-b", default="", help="model for stage B only (default: --model)")
    ap.add_argument("--model-c", default="", help="model for stage C only (default: --model)")
    ap.add_argument("--effort", default="high", help="Claude effort level for the agent's requests")
    ap.add_argument("--stages", default="ABC", help="which agent stages to run, e.g. A")
    ap.add_argument("--script", type=Path, help="JSON of scripted tool calls per stage (--llm scripted)")
    ap.add_argument("--m0", type=Path, help="round 0 only: use this checkpoint instead of training")
    ap.add_argument("--fork", default="", help="RUN:ROUND (ROUND = --round): start this run from another run's "
                    "ledger, reusing its rounds before ROUND and ROUND's training and evaluation")
    ap.add_argument("--steps", type=int, default=2000, help="training steps per round")
    ap.add_argument("--rounds", type=int, default=8,
                    help="rounds after round 0: the lr schedule spans steps * (rounds + 1)")
    ap.add_argument("--pilots", default="off", choices=["off", "optional"],
                    help="off: no pilots, the next round is each rule's test; optional: the agent may pilot a rule "
                         "to justify a share above the cap for new rules")
    ap.add_argument("--kind-weights", default="off", choices=["off", "on"],
                    help="off (default): a rule only picks theorems and every decision of a drawn "
                         "theorem is trained; on: rules may draw some move kinds more (v2_opus_s0)")
    ap.add_argument("--pilot-steps", type=int, default=600)
    ap.add_argument("--pilot-rows", type=int, default=300)
    ap.add_argument("--pilot-parts", type=int, default=12)
    ap.add_argument("--smoke-steps", type=int, default=30,
                    help="training steps that test each new rule's GPU memory and speed (0: no smoke test)")
    ap.add_argument("--max-calls", type=int, default=25, help="tool calls of stage A")
    ap.add_argument("--max-calls-b", type=int, default=40,
                    help="tool calls of stage B (Opus used all 25 in 2 of 3 replays, with smoke-test retries)")
    ap.add_argument("--allow-schedule-mismatch", action="store_true",
                    help="round 0 only: accept an --m0 that was not trained as the first steps of this run's schedule")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-select", action="store_true")
    ap.add_argument("--samples", default="_fast", help="suffix of data/samples/diag*.parquet: _fast (50 parts) or empty (all)")
    ap.add_argument("--select-samples", default="_fast", help="suffix of data/samples/select*.parquet")
    ap.add_argument("--diag-table", type=Path, help="reuse an evaluation table instead of scoring the diagnosis sample")
    ap.add_argument("--eval-procs", type=int, default=EVAL_PROCS,
                    help="evaluate.py processes at once (eval_parallel.py); 1 = a single process")
    a = ap.parse_args()
    EVAL_PROCS = a.eval_procs
    wait_for_hold(a.run)
    th = T.Thresholds(allow_kind_weights=a.kind_weights == "on")
    rd = a.run / f"round{a.round}"
    rd.mkdir(parents=True, exist_ok=True)
    ledger_file = a.run / "ledger.json"
    ledger = json.loads(ledger_file.read_text(encoding="utf-8")) if ledger_file.exists() else {"rounds": []}
    fork_entry, fork_run = None, None
    if a.fork:
        src, _, r = a.fork.rpartition(":")
        if int(r) != a.round:
            raise SystemExit("--fork RUN:ROUND needs --round ROUND")
        fork_run = Path(src)
        src_ledger = json.loads((fork_run / "ledger.json").read_text(encoding="utf-8"))
        fork_entry = next(x for x in src_ledger["rounds"] if x["round"] == a.round)
        if not any(x["round"] < a.round for x in ledger["rounds"]):
            ledger["rounds"] = ([dict(x, run_dir=str(fork_run)) for x in src_ledger["rounds"] if x["round"] < a.round]
                                + [x for x in ledger["rounds"] if x["round"] >= a.round])
            ledger["forked_from"] = {"run": str(fork_run), "round": a.round}
    earlier = sorted((r for r in ledger["rounds"] if r["round"] < a.round), key=lambda r: r["round"])
    prev = earlier[-1] if earlier else None
    old = next((r for r in ledger["rounds"] if r["round"] == a.round), None)  # this round, from an earlier run
    horizon = a.steps * (a.rounds + 1)  # round 0 plus `rounds` rounds, one schedule
    entry: dict = {"round": a.round, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "started",
                   "seconds": {}, "schedule": {"steps_per_round": a.steps, "horizon": horizon}}
    if old:
        entry["first_started"] = old.get("first_started", old.get("started"))
    clock = time.time()

    def lap(name: str, reused: bool = False) -> None:
        """Seconds per step; a step whose output an earlier run of this round left keeps that run's time."""
        nonlocal clock
        if reused and old and name in old.get("seconds", {}):
            entry["seconds"][name] = old["seconds"][name]
            entry.setdefault("reused_steps", []).append(name)
        else:
            entry["seconds"][name] = round(time.time() - clock)
        clock = time.time()
        save_ledger(ledger_file, ledger, entry)

    # 1. Train (script).
    if fork_entry:
        ckpt = Path(fork_entry["checkpoint"])
        entry["train"] = {**fork_entry.get("train", {}), "dir": str(train_dir_of(fork_entry, fork_run)),
                          "forked_from": a.fork}
        lap("train")
    elif a.round == 0 and a.m0:
        # Every round continues one lr schedule of `horizon` steps (the protocol agreed on 2026-11-16), so a reused
        # round 0 must be its first `steps` steps. haiku_s0 reused a model whose own 2,000-step schedule had already
        # decayed; this check keeps that from happening again.
        ckpt = a.m0
        sched = m0_schedule(a.m0)
        entry["train"] = {"reused": str(a.m0), "dir": str(a.m0.parent), "m0_schedule": sched}
        if (sched["steps"], sched["horizon"], sched["offset"]) != (a.steps, horizon, 0):
            msg = (f"--m0 {a.m0} was trained for {sched['steps']} steps of a {sched['horizon']}-step schedule from "
                   f"offset {sched['offset']}; this run continues one {horizon}-step schedule, so round 0 must be its "
                   f"first {a.steps} steps (for example Release checkpoints-1116's round0_v03_s0.pt)")
            if not a.allow_schedule_mismatch:
                raise SystemExit(msg + ". Pass --allow-schedule-mismatch to use it anyway.")
            entry["train"]["schedule_mismatch"] = msg
        lap("train")
    else:
        init = Path(prev["checkpoint"]) if prev else None
        weights = Path(prev["weights"]) if prev and prev.get("weights") else None
        was_done = finished(rd / "train", a.steps)
        ckpt = train(rd / "train", a.steps, init, weights, horizon, a.steps * a.round, a.seed + a.round)
        entry["train"] = {"steps": a.steps, "init": str(init), "weights": str(weights), "dir": str(rd / "train"),
                          "schedule_offset": a.steps * a.round, "seed": a.seed + a.round}
        lap("train", was_done)
    entry["checkpoint"] = str(ckpt)

    # 2. Evaluate (script). The selection set leaves only its totals.
    diag_sample = SAMPLES / f"diag{a.samples}.parquet"
    if fork_entry:
        diag = Path(fork_entry["diag_table"])
        entry["diag_sample"] = fork_entry.get("diag_sample", str(diag_sample))
        diag_sample = Path(entry["diag_sample"])
        if "select" in fork_entry:
            entry["select"] = fork_entry["select"]
            entry["select_sample"] = fork_entry.get("select_sample")
        entry["diag_table"] = str(diag)
        entry["diag_discover"], entry["diag_confirm"] = overview(diag, 0), overview(diag, 1)
        lap("evaluate_diag")
    else:
        diag = a.diag_table or rd / "eval" / "diag.parquet"
        was_done = diag.exists()
        if not was_done:
            evaluate(ckpt, diag_sample, diag)
        entry["diag_sample"] = str(diag_sample)
        entry["diag_table"] = str(diag)
        entry["diag_discover"], entry["diag_confirm"] = overview(diag, 0), overview(diag, 1)
        lap("evaluate_diag", was_done and not a.diag_table)
        if not a.skip_select:
            sel_json = rd / "eval" / "select.json"
            was_done = sel_json.exists()
            if was_done:
                entry["select"] = json.loads(sel_json.read_text())
            else:
                sel = evaluate(ckpt, SAMPLES / f"select{a.select_samples}.parquet", rd / "eval" / "select_private.parquet")
                entry["select"] = overview(sel)
                sel.unlink()
                sel_json.write_text(json.dumps(entry["select"], indent=1))
            entry["select_sample"] = f"select{a.select_samples}.parquet"
            lap("evaluate_select", was_done)

    # 3. Check every rule the round trained with (script), decide on a rollback, carry the plan over.
    base: dict = {}
    if prev:
        rollback = False
        if "select" in entry and "select" in prev:
            better_diag = entry["diag_confirm"]["score"] < prev["diag_confirm"]["score"]
            worse_select = entry["select"]["score"] > prev["select"]["score"]
            rollback = bool(better_diag and worse_select)
        entry["rollback"] = rollback
        # The kind check: against the previous round, and against round 0 for the repair.
        entry["kind_check"] = T.kind_check(prev["diag_table"], str(diag), th)
        first = earlier[0]
        entry["kind_check_m0"] = (entry["kind_check"] if first is prev or not first.get("diag_table")
                                  else T.kind_check(first["diag_table"], str(diag), th))
        entry["repair"] = entry["kind_check_m0"]["harmed_origins"]
        checks = {name: check_rule_round(r, prev, str(diag), rollback, th, entry["kind_check"])
                  for name, r in plan_of(prev).items() if r["share"] > 0}
        entry["checks"] = checks
        entry["predictions"] = {name: c["forecast"] for name, c in checks.items()}  # the agent's own forecasts
        entry["calibration"] = T.calibration(first_check_records(earlier + [entry]), th)
        base, entry["carry_over"] = T.carry_over(plan_of(prev), checks, a.round, str(diag), th,
                                                 entry["calibration"]["protection"])
        if rollback:  # the model learned the diagnosis set, not the skill: keep the old one and diagnose it
            entry["checkpoint"] = prev["checkpoint"]
            diag = Path(prev["diag_table"])
            entry["measured_diag_table"], entry["diag_table"] = entry["diag_table"], str(diag)
    entry["base_plan"] = plan_summary(base)
    base_shares = {k: r["share"] for k, r in base.items()}
    con_confirm = T.confirm_db(str(diag))
    lap("verify")

    # Every round's training draws so far, so that pool.times_sampled counts all of them.
    drawn: list[tuple[str, str]] = []
    for r in earlier + [entry]:
        f = train_dir_of(r, a.run) / "samples.parquet"
        if f.exists() and str(f) not in [x[1] for x in drawn]:
            drawn.append((f"round {r['round']}", str(f)))
    entry["pool_samples"] = [f for _, f in drawn]
    con_pool = T.pool_db(entry["pool_samples"] or None)
    state = T.StageState()

    # 4-6. The agent.
    if a.llm != "none":
        script = json.loads(a.script.read_text()) if a.script else {}
        model = a.model or ("gemini-3.6-flash" if a.llm == "gemini" else MODEL)
        models = {"A": a.model_a or model, "B": a.model_b or model, "C": a.model_c or model}
        options = api_options(a.llm, a.effort)
        shared_client = make_client(a.llm) if a.llm not in ("scripted",) else None
        client = (lambda stage: ScriptedClient(script.get(stage, []))) if a.llm == "scripted" else (lambda stage: shared_client)
        stages: dict = {}
        prev_diag = str(Path(prev["diag_table"])) if prev else None
        con_a = T.stage_a_db(str(diag), prev_diag if prev_diag != str(diag) else None)
        con_full = db.connect()
        db.run(con_full, f"create table diag as {T.diag_view(str(diag), 0)}")
        hist_tables, seen = [], set()
        for r in earlier + [entry]:
            if r.get("diag_table") and r["diag_table"] not in seen and Path(r["diag_table"]).exists():
                seen.add(r["diag_table"])
                hist_tables.append((f"round {r['round']}", r["diag_table"]))
        con_hist = T.history_db(hist_tables)
        baseline = train_log_stats(train_dir_of(entry, a.run))
        protection = (entry.get("calibration") or {}).get("protection", True)  # of high confidence, see agent_tools
        pilot_control: dict = {}
        first_by = max(3, a.max_calls // 2)

        def exec_a(name: str, inp: dict) -> str:
            if name == "run_sql":
                return T.run_sql(con_a, inp.get("query", ""))
            if name == "show_examples":
                return show_examples(con_full, inp.get("where_sql", "true"), inp.get("n", 3))
            if name == "slice_history":
                return T.slice_history(con_hist, inp.get("where_sql", "true"))
            if name == "submit_weakness":
                state.submitted += 1
                if len(state.weaknesses) >= 4:
                    return "REFUSED: 4 weaknesses are already accepted"
                try:
                    card = T.check_weakness(con_confirm, inp, th)
                except (T.Rejected, KeyError) as e:
                    why = refusal(e, inp)
                    state.rejected.append({"stage": "A", "input": inp, "why": why})
                    return f"REFUSED: {why}"
                state.weaknesses[card["name"]] = card
                c = card["confirm"]
                return (f"ACCEPTED as {card['name']}. Confirm half: slice {c['slice']['value']:.3f} "
                        f"({c['slice']['decisions']} decisions, {c['slice']['groups']} theorem groups), comparison "
                        f"{c['rest']['value']:.3f}, gap {c['gap']:+.3f}, 95% interval {c['gap_ci95']}; rank (mean "
                        f"ln(1 + rank_in_kind)) {card['confirm_rank']['slice']:.2f} against "
                        f"{card['confirm_rank']['comparison']:.2f}")
            if name == "finish":
                state.done = True
                state.summaries["A"] = inp.get("summary", "")
                return "stage ended"
            return f"ERROR: unknown tool {name}"

        nudged = {"A": False}

        def nudge_a(calls: int) -> str | None:
            if not nudged["A"] and state.submitted == 0 and calls >= first_by:
                nudged["A"] = True
                return (f"You have used {calls} of {a.max_calls} tool calls and submitted no weakness yet. Submit "
                        "your best candidate now; a refusal still tells you something.")
            return None

        def pilot(rule_name: str) -> str:
            rule = state.rules[rule_name]
            p = rule["prediction"]
            try:  # choose the decisions to score first: a slice with nothing to score should not cost a training
                sets, keep, n_parts = pilot_sets(con_full, p, a.pilot_parts, a.pilot_rows)
            except (T.Rejected, db.Error, ValueError) as e:
                return f"ERROR: {e}"
            pd = rd / "pilots" / rule_name
            w = pd / "weights.tsv.gz"
            pd.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            write_weights(w, con_pool, {"uniform_share": th.min_uniform_share, "rules": {rule_name: 1 - th.min_uniform_share}},
                          {rule_name: rule})
            off = a.steps * (a.round + 1)  # the pilot stands in for the start of the next round
            ck = train(pd / "train", a.pilot_steps, Path(entry["checkpoint"]), w, horizon, off, a.seed)
            if "ckpt" not in pilot_control:  # the control: the same start and steps, uniform sampling
                pilot_control["ckpt"] = train(rd / "pilots" / "_uniform" / "train", a.pilot_steps,
                                              Path(entry["checkpoint"]), None, horizon, off, a.seed)
            res = {}
            for label, c in (("rule", ck), ("uniform", pilot_control["ckpt"])):
                out = evaluate(c, diag_sample, pd / f"{label}.parquet", keep)
                cn = db.connect()
                db.run(cn, f"create table diag as {T.diag_view(str(out), None)}")
                res[label] = pilot_measure(cn, sets)
            g = p.get("guard")
            paired = {"target": T.slice_change(str(pd / "uniform.parquet"), str(pd / "rule.parquet"), p["slice_sql"], None)}
            if g:
                paired["guard"] = T.slice_change(str(pd / "uniform.parquet"), str(pd / "rule.parquet"), g["slice_sql"], None)
            t = paired["target"]
            clear = bool(t["change"] is not None and t["change"] <= -th.effect_min and t["ci95"][1] < 0)
            drawn_n = db.scalar(db.connect(), f"select count(*) from '{pd / 'train' / 'samples.parquet'}'")
            state.pilots[rule_name] = {"steps": a.pilot_steps, "metric": p["metric"], "slice_sql": p["slice_sql"],
                                       **({"guard": {"slice_sql": g["slice_sql"], "metric": g["metric"]}} if g else {}),
                                       "parts_scored": n_parts, "before": pilot_measure(con_full, sets), **res,
                                       "paired": paired, "clear_gain": clear,
                                       "decisions_drawn": int(drawn_n), "seconds": round(time.time() - t0)}
            return json.dumps(state.pilots[rule_name])

        def exec_b(name: str, inp: dict) -> str:
            if name == "query_pool":
                return T.run_sql(con_pool, inp.get("query", ""))
            if name == "slice_history":
                return T.slice_history(con_hist, inp.get("where_sql", "true"))
            if name == "submit_rule":
                state.submitted += 1
                try:
                    rule_name = inp["name"]
                    if rule_name in base:
                        raise T.Rejected(f"{rule_name!r} is a rule of the base plan; it stays without resubmitting")
                    others = [k for k in state.rules if k != rule_name]
                    if len(others) >= th.max_new_rules:
                        raise T.Rejected(f"at most {th.max_new_rules} new rules per round ({', '.join(others)}); "
                                         f"drop one first")
                    card = T.check_rule(con_pool, inp, state.weaknesses, th)
                    for o in others:
                        ov = T.overlap(con_full, card["prediction"]["slice_sql"], state.rules[o]["prediction"]["slice_sql"])
                        if ov > th.max_overlap:
                            raise T.Rejected(f"its prediction slice and {o}'s share {ov:.0%} of the smaller one's "
                                             f"decisions (at most {th.max_overlap:.0%})")
                except (T.Rejected, KeyError) as e:
                    why = refusal(e, inp)
                    state.rejected.append({"stage": "B", "input": inp, "why": why})
                    return f"REFUSED: {why}"
                smoke = ""
                if a.smoke_steps:
                    sm = smoke_test(rd / "smoke" / rule_name, con_pool, rule_name, card, Path(entry["checkpoint"]),
                                    horizon, a.steps * (a.round + 1), a.seed, a.smoke_steps, baseline, th)
                    state.smoke[rule_name] = sm
                    if not sm["ok"]:
                        state.rejected.append({"stage": "B", "input": inp, "why": f"smoke test: {sm['why']}"})
                        return f"REFUSED by the smoke test: {sm['why']}"
                    smoke = (f" Smoke test ({sm['steps']} steps): GPU peak {sm.get('gpu_peak_gb')} GB, "
                             f"{sm.get('s_per_step') or 0:.2f} s per step.")
                state.rules[rule_name] = card
                return f"ACCEPTED as {rule_name}: {json.dumps(card['pool'])}.{smoke}"
            if name == "run_pilot":
                if a.pilots != "optional":
                    return "ERROR: pilots are off in this run"
                if inp.get("rule") not in state.rules:
                    return f"ERROR: unknown rule; this round's rules: {sorted(state.rules)}"
                if inp["rule"] in state.pilots:
                    return "REFUSED: this rule already has a pilot: " + json.dumps(state.pilots[inp["rule"]])
                if len(state.pilots) >= th.max_pilots:
                    return "REFUSED: no pilots left this round"
                return pilot(inp["rule"])
            if name == "drop_rule":
                if inp.get("rule") in base:
                    return "ERROR: rules of the base plan are kept or dropped by the script's checks, not here"
                r = state.rules.get(inp.get("rule"))
                if r is None:
                    return f"ERROR: unknown rule; this round's rules: {sorted(state.rules)}"
                if T.confident(r, th, protection) and not T.pilot_harm(state.pilots.get(inp["rule"]), th):
                    why = (f"you gave {inp['rule']} confidence {r['confidence']} (at least {th.confidence_min}) and "
                           f"nothing measured shows harm")
                    state.rejected.append({"stage": "B", "input": {"drop_rule": inp}, "why": why})
                    return (f"REFUSED: {why}. Keep it; or, if something you found changed your mind, resubmit it "
                            f"with a lower confidence and say what, then withdraw it.")
                state.rules.pop(inp["rule"])
                state.dropped.append({"rule": inp.get("rule"), "reason": inp.get("reason", ""), "card": r})
                return "dropped"
            if name == "finish":
                state.done = True
                state.summaries["B"] = inp.get("summary", "")
                return "stage ended"
            return f"ERROR: unknown tool {name}"

        piloted = lambda: {k for k, p in state.pilots.items() if p.get("clear_gain")}

        def exec_c(name: str, inp: dict) -> str:
            try:
                state.allocation = T.check_allocation(inp, state.rules, base_shares, th, piloted())
            except (T.Rejected, KeyError, TypeError, ValueError) as e:
                state.rejected.append({"stage": "C", "input": inp, "why": str(e)})
                return f"REFUSED: {e}"
            state.done = True
            return "ACCEPTED"

        def record(stage: str, res: dict) -> None:
            stages[stage] = {k: res[k] for k in ("usage", "cost_usd", "turns", "tool_calls", "error")}
            stages[stage]["model"] = models[stage]
            entry["agent_stages"] = stages
            entry["llm"] = {"provider": a.llm, "model": model, "models": models, "options": options, "stages": a.stages,
                            "pilots": a.pilots, "kind_weights": a.kind_weights, "cost_usd": round(sum(s["cost_usd"] or 0 for s in stages.values()), 4)}
            (rd / "cards.json").write_text(state.as_json(), encoding="utf-8")
            lap(f"stage_{stage}")

        history = json.dumps(history_of(earlier, entry), indent=1, ensure_ascii=False)
        base_txt = plan_text(base, entry.get("checks", {}))
        kind_txt = kind_text(entry, th)
        first_a = ("Overview of the discover half, computed by a script (per move kind; then hand-written theorems only):\n"
                   + table_text(entry["diag_discover"]["by_kind"]) + "\n\n" + table_text(entry["diag_discover"]["by_kind_named"])
                   + f"\n\n{kind_txt}"
                   + f"\n\nThe base plan (rules a script keeps for the next round from earlier rounds' checks):\n{base_txt}"
                   + f"\n\nWhat each training run drew, by origin and move kind:\n{draw_mix(drawn)}"
                   + f"\n\nLedger of earlier rounds, and this round's checks:\n{history}")
        sys_a = STAGE_A.format(glossary=DIAG_GLOSSARY, max_weak=4, max_calls=a.max_calls, first_by=first_by,
                               min_dec=th.min_decisions, min_groups=th.min_groups, min_gap=th.min_gap,
                               min_gap_nll=th.min_gap_nll, min_gap_rank=th.min_gap_rank)
        record("A", run_agent(client("A"), sys_a, first_a, T.TOOLS_A, exec_a, rd / "stage_a.json", a.max_calls,
                              done=lambda: state.done, nudge=nudge_a, model=models["A"], api_options=options))
        if state.weaknesses and "B" in a.stages and not stages["A"]["error"]:
            state.done, state.submitted = False, 0
            cards = json.dumps(state.weaknesses, indent=1)
            db.run(con_pool, "create table weakness (name varchar, where_sql varchar, metric varchar)")
            for w in state.weaknesses.values():
                db.run(con_pool, "insert into weakness values (?, ?, ?)", [w["name"], w["where_sql"], w["metric"]])
            pilot_txt = (PILOT_TEXT.format(pilot_steps=a.pilot_steps, effect_min=th.effect_min,
                                           max_piloted=th.max_piloted_share, max_pilots=th.max_pilots,
                                           pilot_minutes=round(a.pilot_steps * 2.1 / 60 * 2 + 10))
                         if a.pilots == "optional" else "")
            sys_b = STAGE_B.format(glossary=POOL_GLOSSARY, max_calls=a.max_calls_b, min_claims=th.min_rule_claims,
                                   max_share=th.max_claim_share, smoke_steps=a.smoke_steps, vram=th.smoke_vram_gb,
                                   slowdown=th.smoke_slowdown, max_new=th.max_new_rules, max_overlap=th.max_overlap,
                                   max_new_share=th.max_new_share, pilot_text=pilot_txt, effect_min=th.effect_min,
                                   effect_min_top=th.effect_min_top, effect_min_kind=th.effect_min_kind,
                                   kind_top1=th.kind_top1_drop, kind_nll=th.kind_nll_rise, repair=th.repair_share,
                                   conf_min=th.confidence_min, calib_n=th.calib_min_n, calib_rate=th.calib_min_rate,
                                   kind_weights_text=KIND_WEIGHTS_ON if th.allow_kind_weights else KIND_WEIGHTS_OFF)
            calib_txt = T.calibration_text(entry.get("calibration"), th)
            record("B", run_agent(client("B"), sys_b,
                                  f"Weakness cards:\n{cards}\n\n{kind_txt}\n\nThe base plan:\n{base_txt}\n\nYour record of "
                                  f"confidence:\n{calib_txt}\n\nWhat each training run drew, by origin and move kind:\n"
                                  f"{draw_mix(drawn)}\n\nLedger of earlier rounds:\n{history}",
                                  T.tools_b(a.pilots == "optional", th.allow_kind_weights), exec_b, rd / "stage_b.json", a.max_calls_b,
                                  done=lambda: state.done, model=models["B"], api_options=options))
        if state.rules and "C" in a.stages and not any(s["error"] for s in stages.values()):
            state.done = False
            room = max(0.0, min(th.max_new_total, th.max_rules_total - sum(base_shares.values())))
            sys_c = STAGE_C.format(max_new_share=th.max_new_share, max_piloted=th.max_piloted_share,
                                   max_new_total=th.max_new_total, max_rules=th.max_rules_total,
                                   min_uniform=th.min_uniform_share)
            first_c = (f"The base plan (fixed shares, {sum(base_shares.values()):.3f} together):\n{base_txt}\n\n"
                       + (f"Repair: the script will take a share of {th.repair_share:.2f} of all draws out of the "
                          f"uniform share you choose (so uniform keeps your share minus {th.repair_share:.2f}) and give "
                          f"it to uniform sampling inside {' and '.join(entry['repair'])} theorems (natural mix of move kinds), "
                          f"because the kind check finds the choice between move kinds there still worse than under "
                          f"the round-0 model. Keep the uniform share at least {th.min_uniform_share:.0%} as usual.\n\n"
                          if entry.get("repair") else "")
                       + f"This round's new rules (at most {room:.3f} together):\n{json.dumps(state.rules, indent=1)}\n\n"
                       f"Smoke tests:\n{json.dumps(state.smoke, indent=1)}\n\nPilots:\n{json.dumps(state.pilots, indent=1)}"
                       f"\n\nLedger:\n{history}")
            record("C", run_agent(client("C"), sys_c, first_c, T.TOOLS_C, exec_c, rd / "stage_c.json", 4,
                                  done=lambda: state.done, model=models["C"], api_options=options))

    # 7. The plan for the next round (script): the base plan, plus the new rules with the shares the agent gave.
    alloc = state.allocation or T.base_allocation(
        base_shares, "no allocation was accepted (no new rule, or a stage failed or did not run): the base plan, "
                     "the rest uniform")
    if entry.get("repair"):  #: natural-mix draws of the harmed origins, out of the uniform share
        alloc = dict(alloc)
        take = min(th.repair_share, alloc["uniform_share"])
        alloc["repair"] = {o: take / len(entry["repair"]) for o in entry["repair"]}
        alloc["uniform_share"] -= take
    plan = {k: dict(r) for k, r in base.items()}
    for k, share in alloc.get("new", {}).items():
        if share > 0:
            plan[k] = {"card": state.rules[k], "share": share, "status": "trial", "since": a.round, "unclear_streak": 0}
    entry["weights_info"] = write_weights(rd / "weights.tsv.gz", con_pool, alloc, {k: r["card"] for k, r in plan.items()})
    entry.update(plan=plan, allocation=alloc, weaknesses=state.weaknesses, rules=state.rules, pilots=state.pilots,
                 smoke=state.smoke, rejected=state.rejected, dropped=state.dropped, summaries=state.summaries,
                 weights=str(rd / "weights.tsv.gz"))
    (rd / "cards.json").write_text(state.as_json(), encoding="utf-8")

    entry["status"] = "finished"
    entry["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    lap("write")
    print(json.dumps({k: entry.get(k) for k in ("round", "checkpoint", "allocation", "carry_over", "rollback", "llm")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
