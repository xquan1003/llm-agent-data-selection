"""One round of the v5 loop: train with the last
plan (theorem weights and focus rules) and model-mined CITE negatives, evaluate, check every rule of that plan
against a control slice and the uniform reference lines, apply the overshoot guard, carry the plan over, then the
agent's stages A and B.

    python loop/run_round_v5.py --run runs/v5_opus_s0 --round 0 --m0 runs/m0_teammate_v03_s0/model.pt \
        --diag-table runs/v2_opus_s0/round0/eval/diag.parquet --select-json runs/v2_opus_s0/round0/eval/select.json \
        --llm anthropic --model claude-opus-5-5
    python loop/run_round_v5.py --run runs/v5_opus_s0 --round 1 --llm anthropic --model claude-opus-5-5

Round r writes runs/<run>/round<r>/:
  train/             the round's training (model.pt, log.jsonl, samples.parquet); round 0 reuses --m0
  eval/diag.parquet  one row per scored decision of the diagnosis sample; eval/select.json the selection totals
  stage_a.json, stage_b.json   transcripts of the agent
  cards.json         weaknesses, new rules, smoke tests, refusals
  smoke/<rule>/      each new rule's smoke test (log only)
  weights.tsv.gz     part, claim, weight, origin for the next round (--weights)
  focus.json         the next round's focus rules (--focus), when there are any
and appends the round to runs/<run>/ledger.json (written after every step).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import common
import db
import agent_tools as T
import eval_parallel as EP
import agent_v5 as A
import run_round as R
import v4 as V
import v5 as V5
from agent_core import MODEL, ScriptedClient, api_options, make_client, run_agent
from common import PYTHON, SAMPLES, TRACES

SMOKE_MIN_COMMIT_GB = 30.0  # commit headroom a smoke test needs (one trainer ~25 GB)


def train(out: Path, steps: int, init: Path | None, weights: Path | None, focus: Path | None, horizon: int,
          offset: int, seed: int, log_every: int = 50) -> Path:
    cmd = [PYTHON, "-u", "-m", "aifol.train.supervised", "--traces", TRACES, "--run", out, "--steps", steps,
           "--seed", seed, "--eval", "FOL", "--eval-every", steps, "--log-every", log_every, "--cache", common.CACHE,
           "--schedule-steps", horizon, "--schedule-offset", offset, *R.RECIPE, *V5.TRAIN_EXTRA]
    if init:
        cmd += ["--init", init]
    if weights:
        cmd += ["--weights", weights]
    if focus:
        cmd += ["--focus", focus]
    if R.finished(out, steps):
        return out / "model.pt"
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("log.jsonl", "eval.jsonl"):
        (out / stale).unlink(missing_ok=True)
    R.sh(cmd, out / "run.out")
    return out / "model.pt"


def keyed(d: dict) -> dict:
    """A dict with (group, kind) keys as JSON-friendly 'GROUP KIND' strings, recursively."""
    if isinstance(d, dict):
        return {(" ".join(k) if isinstance(k, tuple) else k): keyed(v) for k, v in d.items()}
    return d


def round_float(x, nd: int = 4):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: round_float(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [round_float(v, nd) for v in x]
    return x


def check_summary(checks: dict) -> dict:
    out = {}
    for k, c in checks.items():
        e = c.get("effect") or {}
        out[k] = {"type": c["type"], "verdict": c["verdict"], "why": c["why"], "metric": e.get("metric"),
                  "improvement_vs_control_and_uniform": e.get("improvement"), "ci95": e.get("improvement_ci95"),
                  "controlled": e.get("controlled"), "control_sql": e.get("control_sql"),
                  "uncontrolled_improvement": e.get("uncontrolled_improvement"),
                  "ours_change": e.get("ours_change"), "uniform_change": e.get("uniform_change"),
                  "ours_change_control": e.get("ours_change_control"),
                  "uniform_change_control": e.get("uniform_change_control"),
                  "forecast_at_least": c["forecast"]["at_least"], "confidence": c["forecast"]["confidence"]}
    return round_float(out, 3)


def history_of(earlier: list[dict], entry: dict) -> list[dict]:
    """Earlier rounds as the agent sees them: the plan each round made, what its next round's checks said, and how
    the line stood against the uniform lines."""
    out = []
    for r in earlier:
        out.append(round_float({
            "round": r["round"],
            "select_vs_uniform": (r.get("select_vs_uniform") or {}).get("ours_minus_uniform_mean"),
            "diag_score_vs_uniform": {k: (r.get("overall") or {}).get(k) for k in
                                      ("score", "uniform_score_by_seed", "effect", "ci95")} if r.get("overall") else None,
            "checks_of_the_plan_it_trained_with": check_summary(r.get("checks", {})),
            "carry_over": (r.get("carry_over") or {}).get("rules"),
            "weaknesses": {k: {"where_sql": v["where_sql"], "metric": v["metric"]} for k, v in r.get("weaknesses", {}).items()},
            "base_plan_revisions": r.get("revisions"),
            "plan_it_made": r.get("plan_summary"),
            "planned_draws_by_kind": (r.get("plan_mix") or {}).get("by_kind"),
        }, 3))
    if earlier:
        out.append({"this_round_checks": check_summary(entry.get("checks", {})),
                    "carry_over": (entry.get("carry_over") or {}).get("rules")})
    return out


def smoke(out: Path, con_pool, plan: dict, init: Path, horizon: int, offset: int, seed: int, steps: int,
          th: V.V4Thresholds) -> dict:
    """A few training steps with the plan so far: does it fit in GPU memory, how fast does it run?"""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    alloc = {"uniform_share": 1 - sum(e["share"] for e in plan["theorem"].values()),
             "rules": {k: e["share"] for k, e in plan["theorem"].items()}}
    cw = V.claim_weights(con_pool, alloc, {k: e["card"] for k, e in plan["theorem"].items()})
    w = out / "weights.tsv.gz"
    V.write_weights(w, con_pool, cw)
    f = V.focus_json(plan["focus"], out / "focus.json") if plan["focus"] else None
    t0 = time.time()
    try:
        train(out / "train", steps, init, w, f, horizon, offset, seed, log_every=max(1, steps // 3))
        res, failed = R.train_log_stats(out / "train"), None
    except subprocess.CalledProcessError:
        res, failed = {}, "the training process failed (see its run.out)"
    for p in (out / "train").glob("model*.pt"):
        p.unlink()
    (out / "weights.tsv.gz").unlink(missing_ok=True)
    res.update(steps=steps, seconds=round(time.time() - t0))
    why = failed
    if why is None:
        if (res.get("oom_skipped") or 0) > th.max_oom_skipped:
            why = f"{res['oom_skipped']} of {steps} batches ran out of GPU memory"
        elif not res.get("records"):
            why = "no training step was measured (see the smoke test's run.out)"
        elif (res.get("gpu_peak_gb") or 0) > th.smoke_vram_gb:
            why = f"GPU memory peaked at {res['gpu_peak_gb']} GB (limit {th.smoke_vram_gb:.0f} GB)"
        elif (res.get("s_per_step") or 0) > th.smoke_max_s_per_step:
            why = f"{res['s_per_step']:.2f} s per step (limit {th.smoke_max_s_per_step} s)"
    res.update(ok=why is None, why=why)
    (out / "smoke.json").write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--llm", default="scripted", choices=["scripted", "anthropic", "none"])
    ap.add_argument("--model", default="")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--stages", default="AB")
    ap.add_argument("--script", type=Path, help="JSON of scripted tool calls per stage (--llm scripted)")
    ap.add_argument("--m0", type=Path, help="round 0 only: use this checkpoint instead of training")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--rounds", type=int, default=8, help="rounds after round 0: the lr schedule spans steps * (rounds + 1)")
    ap.add_argument("--smoke-steps", type=int, default=30)
    ap.add_argument("--max-calls", type=int, default=25, help="tool calls of stage A")
    ap.add_argument("--max-calls-b", type=int, default=45, help="tool calls of stage B")
    ap.add_argument("--allow-schedule-mismatch", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", default="", help="suffix of data/samples/diag*.parquet ('' = all parts)")
    ap.add_argument("--select-samples", default="_fast")
    ap.add_argument("--diag-table", type=Path, help="reuse an evaluation table of this round's model")
    ap.add_argument("--select-json", type=Path, help="reuse the selection totals of this round's model")
    ap.add_argument("--eval-procs", type=int, default=R.EVAL_PROCS)
    a = ap.parse_args()
    R.EVAL_PROCS = a.eval_procs
    R.wait_for_hold(a.run)
    th, tha = V5.V5Thresholds(), T.Thresholds()
    rd = a.run / f"round{a.round}"
    rd.mkdir(parents=True, exist_ok=True)
    ledger_file = a.run / "ledger.json"
    ledger = json.loads(ledger_file.read_text(encoding="utf-8")) if ledger_file.exists() else \
        {"rounds": [], "scheme": "v5", "mined_negatives": V5.MINED_NEGATIVES}
    earlier = sorted((r for r in ledger["rounds"] if r["round"] < a.round), key=lambda r: r["round"])
    prev = earlier[-1] if earlier else None
    old = next((r for r in ledger["rounds"] if r["round"] == a.round), None)
    horizon = a.steps * (a.rounds + 1)
    entry: dict = {"round": a.round, "scheme": "v5", "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "status": "started", "seconds": {}, "schedule": {"steps_per_round": a.steps, "horizon": horizon}}
    clock = time.time()

    def lap(name: str, reused: bool = False) -> None:
        nonlocal clock
        if reused and old and name in old.get("seconds", {}):
            entry["seconds"][name] = old["seconds"][name]
        else:
            entry["seconds"][name] = round(time.time() - clock)
        clock = time.time()
        R.save_ledger(ledger_file, ledger, entry)

    # 1. Train.
    if a.round == 0:
        if not a.m0:
            raise SystemExit("round 0 needs --m0")
        ckpt = a.m0
        sched = R.m0_schedule(a.m0)
        entry["train"] = {"reused": str(a.m0), "dir": str(a.m0.parent), "m0_schedule": sched}
        if (sched["steps"], sched["horizon"], sched["offset"]) != (a.steps, horizon, 0) and not a.allow_schedule_mismatch:
            raise SystemExit(f"--m0 was not trained as the first {a.steps} steps of a {horizon}-step schedule: {sched}")
        lap("train")
    else:
        init = Path(prev["checkpoint"])
        weights = Path(prev["weights"]) if prev.get("weights") else None
        focus = Path(prev["focus_file"]) if prev.get("focus_file") else None
        was_done = R.finished(rd / "train", a.steps)
        ckpt = train(rd / "train", a.steps, init, weights, focus, horizon, a.steps * a.round, a.seed + a.round)
        entry["train"] = {"steps": a.steps, "init": str(init), "weights": str(weights), "focus": str(focus),
                          "dir": str(rd / "train"), "schedule_offset": a.steps * a.round, "seed": a.seed + a.round,
                          **R.train_log_stats(rd / "train")}
        entry["actual_mix"] = round_float(keyed(V.actual_mix(str(rd / "train" / "samples.parquet"))))
        lap("train", was_done)
    entry["checkpoint"] = str(ckpt)

    # 2. Evaluate.
    diag_sample = SAMPLES / f"diag{a.samples}.parquet"
    diag = a.diag_table or rd / "eval" / "diag.parquet"
    was_done = diag.exists()
    if not was_done:
        R.evaluate(ckpt, diag_sample, diag)
    entry.update(diag_sample=str(diag_sample), diag_table=str(diag), diag_discover=R.overview(diag, 0),
                 diag_confirm=R.overview(diag, 1))
    lap("evaluate_diag", was_done and not a.diag_table)
    sel_json = a.select_json or rd / "eval" / "select.json"
    was_done = sel_json.exists()
    if was_done:
        entry["select"] = json.loads(sel_json.read_text())
    else:
        sel = R.evaluate(ckpt, SAMPLES / f"select{a.select_samples}.parquet", rd / "eval" / "select_private.parquet")
        entry["select"] = R.overview(sel)
        sel.unlink()
        sel_json.write_text(json.dumps(entry["select"], indent=1))
    entry["select_sample"] = f"select{a.select_samples}.parquet"
    entry["select_vs_uniform"] = round_float(V.select_compare(entry["select"], a.round))
    lap("evaluate_select", was_done and not a.select_json)

    # 3. Check the rules the round trained with, against the uniform lines; carry the plan over.
    base = {"focus": {}, "theorem": {}}
    if prev:
        before, after = prev["diag_table"], str(diag)
        entry["overall"] = round_float(V.score_vs_uniform(before, after, a.round), 5)
        entry["side_effects"] = round_float(V.kind_side_effects(after, a.round))
        checks = {}
        for kind in ("focus", "theorem"):
            for name, e in (prev.get("plan") or {}).get(kind, {}).items():
                p = e["card"]["prediction"]
                control = p.get("compare_sql") or V5.default_control(
                    p["slice_sql"], (e["card"].get("condition") or {}).get("kind") if kind == "focus" else None)
                eff = V5.vs_uniform_controlled(before, after, a.round, p["slice_sql"], control, p["metric"], th)
                v, why = V.verdict(eff, float(p["at_least"]), th)
                if eff.get("controlled"):
                    why = why.replace("improvement vs uniform", "improvement vs control and uniform")
                elif eff.get("effect") is not None:
                    why += f" [not controlled: {eff.get('why_uncontrolled')}]"
                checks[name] = {"type": kind, "verdict": v, "why": why, "effect": round_float(eff, 5),
                                "forecast": {"at_least": p["at_least"], "metric": p["metric"],
                                             "confidence": e["card"].get("confidence")}}
        entry["checks"] = checks
        base, entry["carry_over"] = V.carry_over(prev.get("plan") or {}, checks, entry["overall"], th, a.round)
        # v5: an adjust = false rule whose favoured kind is now over-predicted is made weaker
        entry["overshoot"] = round_float(V5.apply_overshoot(base, entry["carry_over"]["rules"], after, th), 4)
    entry["calibration"] = {"this_round": round_float(V5.calibration(str(diag), 1), 4),
                            "uniform_same_round": [round_float(V5.calibration(t, 1), 4) for t in V.uniform_tables(a.round)]}
    entry["base_plan"] = V.plan_summary(base)
    lap("verify")

    # The tables the agent works with.
    drawn = [str(Path(r["train"]["dir"]) / "samples.parquet") for r in earlier + [entry]
             if r.get("train", {}).get("dir") and (Path(r["train"]["dir"]) / "samples.parquet").exists()]
    con_pool = T.pool_db(drawn or None, lock=False)
    db.run(con_pool, f"create table pd as select part::varchar as part, claim, origin::varchar as origin, row, "
                     f"kind::varchar as kind, goal_width, k_from_end, lemma_cites_all, lemma_synthetic, claim_usable, "
                     f"n_drawn from '{V.POOL_DECISIONS}'")
    db.run(con_pool, "create table weakness (name varchar, where_sql varchar, metric varchar)")
    T.locked(con_pool)
    con_confirm = T.confirm_db(str(diag))
    first_table = earlier[0]["diag_table"] if earlier else str(diag)
    cells_now = V.cell_stats(str(diag), 0)
    cells_m0 = V.cell_stats(first_table, 0)
    cells_u = V.mean_stats([V.cell_stats(t, 0) for t in V.uniform_tables(a.round)])
    cells_u8 = V.mean_stats([V.cell_stats(t, 0) for t in V.uniform_tables(8)])
    calib_cols = [(f"round {a.round}", V5.calibration(str(diag), 0))]
    if earlier:
        calib_cols.append(("round 0", V5.calibration(first_table, 0)))
    calib_cols.append((f"uniform mean, round {a.round}", V.mean_stats([V5.calibration(t, 0) for t in V.uniform_tables(a.round)])))

    state = T.StageState()
    revisions: list = []  # base-plan rules the agent weakened or dropped (revise_rule)
    state_focus: dict = {}
    state_theorem: dict = {}

    def plan_so_far(extra_focus: dict | None = None, extra_theorem: dict | None = None) -> dict:
        f = {k: {"card": e["card"], "mult": e["mult"]} for k, e in base["focus"].items()}
        f.update({k: {"card": c, "mult": c["mult"]} for k, c in state_focus.items()})
        f.update(extra_focus or {})
        t = {k: {"card": e["card"], "share": e["share"]} for k, e in base["theorem"].items()}
        t.update({k: {"card": c, "share": c["share"]} for k, c in state_theorem.items()})
        t.update(extra_theorem or {})
        return {"focus": f, "theorem": t}

    def claim_w_of(plan: dict) -> dict:
        alloc = {"uniform_share": 1 - sum(e["share"] for e in plan["theorem"].values()),
                 "rules": {k: e["share"] for k, e in plan["theorem"].items()}}
        return V.claim_weights(con_pool, alloc, {k: e["card"] for k, e in plan["theorem"].items()})

    def mix_of(plan: dict) -> dict:
        return V.plan_mix(con_pool, claim_w_of(plan), V.plan_rules(plan))

    if a.llm != "none":
        script = json.loads(a.script.read_text()) if a.script else {}
        model = a.model or MODEL
        options = api_options(a.llm, a.effort)
        shared = make_client(a.llm) if a.llm != "scripted" else None
        client = (lambda stage: ScriptedClient(script.get(stage, []))) if a.llm == "scripted" else (lambda stage: shared)
        stages: dict = {}
        prev_diag = prev["diag_table"] if prev else None
        con_a = T.stage_a_db(str(diag), prev_diag if prev_diag != str(diag) else None)
        con_full = db.connect()
        db.run(con_full, f"create table diag as {T.diag_view(str(diag), 0)}")
        hist, seen = [], set()
        for r in earlier + [entry]:
            if r.get("diag_table") and r["diag_table"] not in seen:
                seen.add(r["diag_table"])
                hist.append((f"round {r['round']}", r["diag_table"]))
        con_hist = T.history_db(hist)
        con_u = V.uniform_history_db()
        first_by = max(3, a.max_calls // 2)
        train_offset = a.steps * (a.round + 1)

        def exec_common(name: str, inp: dict) -> str | None:
            if name == "slice_history":
                return T.slice_history(con_hist, inp.get("where_sql", "true"))
            if name == "uniform_history":
                return V.uniform_history(con_u, inp.get("where_sql", "true"))
            return None

        def exec_a(name: str, inp: dict) -> str:
            r = exec_common(name, inp)
            if r is not None:
                return r
            if name == "run_sql":
                return T.run_sql(con_a, inp.get("query", ""))
            if name == "show_examples":
                return R.show_examples(con_full, inp.get("where_sql", "true"), inp.get("n", 3))
            if name == "submit_weakness":
                state.submitted += 1
                if len(state.weaknesses) >= 4:
                    return "REFUSED: 4 weaknesses are already accepted"
                if not (inp.get("compare_sql") or "").strip():
                    return "REFUSED: compare_sql is required: say which decisions the slice should be compared with"
                try:
                    card = T.check_weakness(con_confirm, inp, tha)
                except (T.Rejected, KeyError) as e:
                    why = R.refusal(e, inp)
                    state.rejected.append({"stage": "A", "input": inp, "why": why})
                    return f"REFUSED: {why}"
                state.weaknesses[card["name"]] = card
                c = card["confirm"]
                return (f"ACCEPTED as {card['name']}. Confirm half: slice {c['slice']['value']:.3f} "
                        f"({c['slice']['decisions']} decisions, {c['slice']['groups']} theorem groups), comparison "
                        f"{c['rest']['value']:.3f} (compare_sql: {card['compare_sql']}), gap {c['gap']:+.3f}, 95% "
                        f"interval {[round(x, 3) for x in c['gap_ci95']]}")
            if name == "finish":
                state.done = True
                state.summaries["A"] = inp.get("summary", "")
                return "stage ended"
            return f"ERROR: unknown tool {name}"

        def prediction_of(inp: dict, default_slice: str | None, mult: float | None) -> dict:
            p = dict(inp.get("prediction") or {})
            for key in ("metric", "at_least"):
                if key not in p:
                    raise V.Rejected("prediction needs slice_sql, metric and at_least")
            if p["metric"] not in V.VERDICT_METRICS:
                raise V.Rejected(f"prediction metric must be one of {V.VERDICT_METRICS}")
            p["slice_sql"] = (p.get("slice_sql") or "").strip() or default_slice
            if not p["slice_sql"]:
                raise V.Rejected("prediction needs a slice_sql")
            T.check_expression(p["slice_sql"], T.DIAG_COLUMNS)
            p["at_least"] = float(p["at_least"])
            if mult is not None and mult < 1 and p["at_least"] > 0:
                raise V.Rejected("a rule with mult < 1 draws its own slice less: predict the largest loss you accept "
                                 "there (at_least <= 0)")
            n, g = db.one(con_confirm, f"select count(*), count(distinct grp) from diag where coalesce(({p['slice_sql']}), false)")
            if n < th.min_slice_decisions or g < th.min_slice_groups:
                raise V.Rejected(f"the prediction slice has {n} decisions of {g} theorem groups on the confirm half "
                                 f"(need {th.min_slice_decisions} and {th.min_slice_groups}) to be checked")
            cmp = (p.get("compare_sql") or "").strip()  # v5: the control slice of the check
            if cmp:
                T.check_expression(cmp, T.DIAG_COLUMNS)
                nc = db.one(con_confirm, f"select count(*) from diag where coalesce(({cmp}), false) "
                                         f"and not coalesce(({p['slice_sql']}), false)")[0]
                if nc < th.min_control_decisions:
                    raise V.Rejected(f"the control slice (compare_sql without the slice) has {nc} decisions on the "
                                     f"confirm half (need {th.min_control_decisions})")
                p["compare_sql"] = cmp
            else:
                p.pop("compare_sql", None)
            for o, c in {**state_focus, **state_theorem}.items():
                if o == inp.get("name"):
                    continue
                ov = T.overlap(con_full, p["slice_sql"], c["prediction"]["slice_sql"])
                if ov > 0.20:
                    raise V.Rejected(f"its prediction slice shares {ov:.0%} of the smaller one's decisions with {o}'s "
                                     f"(at most 20%), so the check could not tell the two apart")
            conf = inp.get("confidence")
            if conf is None or not 0 <= float(conf) <= 1:
                raise V.Rejected("confidence is a probability from 0 to 1")
            return p

        def accept(name: str, card: dict, kind: str) -> str:
            plan = plan_so_far({name: {"card": card, "mult": card["mult"]}} if kind == "focus" else None,
                               {name: {"card": card, "share": card["share"]}} if kind == "theorem" else None)
            mix = mix_of(plan)
            low = [f"{k} {mix['by_kind'][k]:.1%} (floor {f:.0%})" for k, f in th.kind_floor.items() if mix["by_kind"][k] < f]
            if low:
                raise V.Rejected("the plan would leave too few draws on " + ", ".join(low))
            card["plan_draws_by_kind"] = round_float(mix["by_kind"])
            sm = ""
            # v5: only theorem rules are smoke-tested (a focus rule changes which rows of a drawn theorem are drawn,
            # not which theorems, so not the batches' size; every v4 smoke test of a focus rule passed), and only
            # with commit headroom for a second trainer next to this process: with the mined negatives a trainer
            # holds ~25 GB of commit, and v4b's smoke tests already took the machine to 64.7 of 67.4 GB
            room = EP.machine()["commit_gb"]
            if a.smoke_steps and kind == "theorem" and room < SMOKE_MIN_COMMIT_GB:
                state.smoke[name] = {"ok": True, "skipped": f"commit headroom {room:.1f} GB < {SMOKE_MIN_COMMIT_GB} GB"}
                sm = " Smoke test skipped (not enough free memory for a second training process)."
            elif a.smoke_steps and kind == "theorem":
                res = smoke(rd / "smoke" / name, con_pool, plan, Path(entry["checkpoint"]), horizon, train_offset,
                            a.seed, a.smoke_steps, th)
                state.smoke[name] = res
                if not res["ok"]:
                    raise V.Rejected(f"smoke test: {res['why']}")
                sm = f" Smoke test: GPU peak {res.get('gpu_peak_gb')} GB, {res.get('s_per_step') or 0:.2f} s/step."
            (state_focus if kind == "focus" else state_theorem)[name] = card
            return (f"ACCEPTED as {name}. Planned draws by kind with it: " +
                    ", ".join(f"{k} {v:.1%}" for k, v in mix["by_kind"].items()) + "." + sm)

        def exec_b(name: str, inp: dict) -> str:
            r = exec_common(name, inp)
            if r is not None:
                return r
            if name == "query_pool":
                return T.run_sql(con_pool, inp.get("query", ""))
            if name == "preview_plan":
                try:
                    extra = {}
                    for i, x in enumerate(inp.get("rules") or []):
                        m = float(x.get("mult", 1))
                        if not th.mult_min <= m <= th.mult_max:
                            raise V.Rejected(f"mult must be in [{th.mult_min}, {th.mult_max}]")
                        c = V.normalize_condition(x)
                        extra[f"_preview{i}"] = {"card": {"condition": c, "condition_sql": V.condition_sql(c)}, "mult": m}
                    now = plan_so_far()
                    return V.mix_text([("plan so far", mix_of(now)), ("with these rules", mix_of(plan_so_far(extra)))])
                except (V.Rejected, T.Rejected, db.Error, KeyError, TypeError, ValueError) as e:
                    return f"ERROR: {e}"
            if name in ("submit_focus", "submit_rule"):
                state.submitted += 1
                try:
                    rn = inp["name"]
                    if rn in base["focus"] or rn in base["theorem"]:
                        raise V.Rejected(f"{rn!r} is a rule of the base plan")
                    if name == "submit_focus":
                        others = [k for k in state_focus if k != rn]
                        if len(others) >= th.max_new_focus:
                            raise V.Rejected(f"at most {th.max_new_focus} new focus rules per round ({others}); drop one first")
                        if len(base["focus"]) + len(others) >= th.max_focus:
                            raise V.Rejected(f"the plan already has {th.max_focus} focus rules")
                        m = float(inp["mult"])
                        if not th.mult_min <= m <= th.mult_max:
                            raise V.Rejected(f"mult must be in [{th.mult_min}, {th.mult_max}]")
                        cond = V.normalize_condition(inp)
                        if V.is_state_only(cond):
                            raise V.Rejected("a rule on origin or goal_width alone only changes which goals inside a "
                                             "theorem are drawn; add a condition on the move (kind, k_from_end, lemma), "
                                             "or use a theorem rule to change how often theorems are drawn")
                        if inp.get("weakness") and inp["weakness"] not in state.weaknesses:
                            raise V.Rejected(f"weakness must be one of {sorted(state.weaknesses)} or left out")
                        csql = V.condition_sql(cond)
                        pred = prediction_of(inp, csql, m)
                        before = plan_so_far()
                        card = {"type": "focus", "weakness": inp.get("weakness"), "hypothesis": inp.get("hypothesis", ""),
                                "condition": cond, "condition_sql": csql, "mult": m, "prediction": pred,
                                "adjust": inp.get("adjust", True) is not False,
                                "confidence": float(inp["confidence"]),
                                "matched_share_before": round(V.matched_share(con_pool, claim_w_of(before),
                                                                              V.plan_rules(before), cond), 4)}
                        msg = accept(rn, card, "focus")
                        after = plan_so_far()
                        card["matched_share_after"] = round(V.matched_share(con_pool, claim_w_of(after),
                                                                            V.plan_rules(after), cond), 4)
                        return msg + (f" Its decisions: {card['matched_share_before']:.1%} of the draws before, "
                                      f"{card['matched_share_after']:.1%} with it.")
                    others = [k for k in state_theorem if k != rn]
                    if len(others) >= th.max_new_theorem:
                        raise V.Rejected(f"at most {th.max_new_theorem} new theorem rules per round")
                    if len(base["theorem"]) + len(others) >= th.max_theorem:
                        raise V.Rejected(f"the plan already has {th.max_theorem} theorem rules")
                    share = float(inp["share"])
                    if not 0 < share <= th.max_rule_share:
                        raise V.Rejected(f"share must be in (0, {th.max_rule_share}]")
                    total = share + sum(e["share"] for e in base["theorem"].values()) + \
                        sum(c["share"] for k, c in state_theorem.items() if k != rn)
                    if total > th.max_rules_total + 1e-9:
                        raise V.Rejected(f"theorem rules would get {total:.0%} together (at most {th.max_rules_total:.0%})")
                    pred = prediction_of(inp, None, None)
                    sub = dict(inp, prediction={"slice_sql": pred["slice_sql"], "metric": "rank", "at_least": 0.0})
                    card = T.check_rule(con_pool, sub, state.weaknesses, tha)
                    card.update(type="theorem", share=share, prediction=pred)
                    return accept(rn, card, "theorem")
                except (V.Rejected, T.Rejected, KeyError, TypeError, ValueError, db.Error) as e:
                    why = R.refusal(e, inp)
                    state.rejected.append({"stage": "B", "input": inp, "why": why})
                    return f"REFUSED: {why}"
            if name == "revise_rule":
                rn, act = inp.get("rule"), inp.get("action")
                kind = "focus" if rn in base["focus"] else "theorem" if rn in base["theorem"] else None
                if kind is None:
                    return (f"ERROR: {rn!r} is not a rule of the base plan ({sorted(base['focus']) + sorted(base['theorem'])}); "
                            f"withdraw this round's own rules with drop_rule")
                if not (inp.get("reason") or "").strip():
                    return "REFUSED: give the measurement that justifies the revision as the reason"
                old = dict(base[kind][rn])
                if act == "drop":
                    base[kind].pop(rn)
                elif act == "weaken":
                    try:
                        if kind == "focus":
                            new = float(inp["mult"])
                            m0 = old["mult"]
                            if not (1 <= new < m0 if m0 > 1 else m0 < new <= 1):
                                raise ValueError(f"the new mult must lie between 1 and the old {m0:g} (excluding the old)")
                            base[kind][rn] = dict(old, mult=new, revised=a.round)
                        else:
                            new = float(inp["share"])
                            if not 0 < new < old["share"]:
                                raise ValueError(f"the new share must lie between 0 and the old {old['share']:g}")
                            base[kind][rn] = dict(old, share=new, revised=a.round)
                    except (KeyError, TypeError, ValueError) as e:
                        state.rejected.append({"stage": "B", "input": inp, "why": str(e)})
                        return f"REFUSED: {e}"
                else:
                    return "ERROR: action must be weaken or drop"
                revisions.append({"rule": rn, "action": act, "old": {k: old.get(k) for k in ("mult", "share")},
                                  "new": {k: base[kind].get(rn, {}).get(k) for k in ("mult", "share")},
                                  "reason": inp.get("reason", "")})
                mix = mix_of(plan_so_far())
                return (f"{act} {rn}: done. Planned draws by kind now: "
                        + ", ".join(f"{k} {v:.1%}" for k, v in mix["by_kind"].items()))
            if name == "drop_rule":
                rn = inp.get("rule")
                if rn in base["focus"] or rn in base["theorem"]:
                    return "ERROR: rules of the base plan are kept or dropped by the script's checks"
                card = state_focus.pop(rn, None) or state_theorem.pop(rn, None)
                if card is None:
                    return f"ERROR: unknown rule; this round's: {sorted(state_focus) + sorted(state_theorem)}"
                state.dropped.append({"rule": rn, "reason": inp.get("reason", ""), "card": card})
                return "dropped"
            if name == "finish":
                state.done = True
                state.summaries["B"] = inp.get("summary", "")
                return "stage ended"
            return f"ERROR: unknown tool {name}"

        def record(stage: str, res: dict) -> None:
            stages[stage] = {k: res[k] for k in ("usage", "cost_usd", "turns", "tool_calls", "error")}
            stages[stage]["model"] = model
            entry["agent_stages"] = stages
            entry["llm"] = {"provider": a.llm, "model": model, "options": options,
                            "cost_usd": round(sum(s["cost_usd"] or 0 for s in stages.values()), 4)}
            (rd / "cards.json").write_text(json.dumps({**json.loads(state.as_json()), "focus_rules": state_focus,
                                                       "theorem_rules": state_theorem}, indent=1, ensure_ascii=False),
                                           encoding="utf-8")
            lap(f"stage_{stage}")

        history = A.dumps(history_of(earlier, entry))
        base_plan = plan_so_far()
        mix_base = mix_of(base_plan)
        mixes = [("next round under the base plan", mix_base)]
        if entry.get("actual_mix"):
            act = entry["actual_mix"]
            mixes.insert(0, ("this round's training (actual)", {"cells": {tuple(k.split(" ")): v for k, v in act["cells"].items()},
                                                                "by_kind": act["by_kind"]}))
        uni = V.plan_mix(con_pool, None, [])
        mixes.insert(0, ("uniform sampling", uni))
        sel = entry["select_vs_uniform"]
        standing = {"selection_set": sel, "diagnosis_confirm_half": entry.get("overall")}
        tables = (f"Score by origin group and move kind (discover half). score_part: the cell's part of the score "
                  f"(cells add up to the score); top1 among all moves; kind_nll: -ln p(right move kind); inkind_nll: "
                  f"nll minus kind_nll (which move inside the kind):\n"
                  + V.cell_text([(f"round {a.round} (this model)", cells_now)]
                                + ([("round 0", cells_m0)] if earlier else [])
                                + [(f"uniform mean, round {a.round}", cells_u), ("uniform mean, round 8", cells_u8)],
                                fields=("score_part",))
                  + "\n\n" + V.cell_text([(f"round {a.round}", cells_now), (f"uniform round {a.round}", cells_u)],
                                         fields=("top1", "kind_nll", "inkind_nll"))
                  + "\n\nCalibration of the move-kind choice (discover half): each kind's share of the decisions, "
                    "and the mean probability each model gives it (equal for a calibrated model):\n"
                  + V5.calibration_text(calib_cols)
                  + "\n\nShare of training draws by cell:\n" + V.mix_text(mixes)
                  + f"\n\nWhere this line stands against the uniform lines (same round):\n{A.dumps(standing)}")
        if entry.get("side_effects"):
            tables += ("\n\nMove-kind side effects (confirm half; WORSE = worse than every uniform seed by more than "
                       f"{entry['side_effects']['kind_margin']} kind_nll or {entry['side_effects']['top1_margin']} top1):\n"
                       + V.side_effects_text(entry["side_effects"]))
        if entry.get("overshoot"):
            tables += ("\n\nOvershoot check of the adjust = false rules (confirm half; mean p of the rule's kind minus "
                       "that kind's share of the decisions, over the goals where its moves are candidates):\n"
                       + A.dumps(entry["overshoot"]))
        base_txt = A.dumps(entry["base_plan"]) if entry["base_plan"] else "(empty: the next round is uniform unless you add rules)"
        first_a = (f"Round {a.round}.\n\n{tables}\n\nBase plan for the next round:\n{base_txt}\n\n"
                   f"Earlier rounds of this line and this round's checks:\n{history}")
        sys_a = A.fmt(A.STAGE_A, th, glossary=A.GLOSSARY_A, max_weak=4, max_calls=a.max_calls, first_by=first_by,
                      min_dec=tha.min_decisions, min_groups=tha.min_groups, min_gap=tha.min_gap,
                      min_gap_nll=tha.min_gap_nll, min_gap_rank=tha.min_gap_rank)
        nudged = {"A": False}

        def nudge_a(calls: int) -> str | None:
            if not nudged["A"] and state.submitted == 0 and calls >= first_by:
                nudged["A"] = True
                return f"You have used {calls} of {a.max_calls} tool calls and submitted no weakness yet."
            return None

        if "A" in a.stages:
            record("A", run_agent(client("A"), sys_a, first_a, A.TOOLS_A, exec_a, rd / "stage_a.json", a.max_calls,
                                  done=lambda: state.done, nudge=nudge_a, model=model, api_options=options))
        if "B" in a.stages and not any(s["error"] for s in stages.values()):
            state.done, state.submitted = False, 0
            for w in state.weaknesses.values():
                db.run(con_pool, "insert into weakness values (?, ?, ?)", [w["name"], w["where_sql"], w["metric"]])
            sys_b = A.fmt(A.STAGE_B, th, glossary=A.GLOSSARY_B, pd_glossary=A.PD_GLOSSARY, smoke_steps=a.smoke_steps,
                          vram=th.smoke_vram_gb, max_s=th.smoke_max_s_per_step, max_overlap=0.20,
                          max_calls=a.max_calls_b)
            first_b = (f"Round {a.round}. Weakness cards:\n{A.dumps(state.weaknesses)}\n\nStage A's summary:\n"
                       f"{state.summaries.get('A', '')}\n\n{tables}\n\nBase plan (kept by the script):\n{base_txt}\n\n"
                       f"Earlier rounds and this round's checks:\n{history}")
            record("B", run_agent(client("B"), sys_b, first_b, A.TOOLS_B, exec_b, rd / "stage_b.json", a.max_calls_b,
                                  done=lambda: state.done, model=model, api_options=options))

    # 4. The plan for the next round: the base plan plus this round's accepted rules.
    plan = {"focus": {k: dict(e) for k, e in base["focus"].items()},
            "theorem": {k: dict(e) for k, e in base["theorem"].items()}}
    for k, c in state_focus.items():
        plan["focus"][k] = {"card": c, "mult": c["mult"], "status": "trial", "since": a.round, "unclear_streak": 0}
    for k, c in state_theorem.items():
        plan["theorem"][k] = {"card": c, "share": c["share"], "status": "trial", "since": a.round, "unclear_streak": 0}
    cw = claim_w_of(plan)
    entry["weights_info"] = V.write_weights(rd / "weights.tsv.gz", con_pool, cw)
    entry["weights"] = str(rd / "weights.tsv.gz")
    if plan["focus"]:
        entry["focus_file"] = str(V.focus_json(plan["focus"], rd / "focus.json"))
    else:
        entry.pop("focus_file", None)
        (rd / "focus.json").unlink(missing_ok=True)
    entry["plan"] = plan
    entry["plan_summary"] = V.plan_summary(plan)
    entry["uniform_share"] = round(1 - sum(e["share"] for e in plan["theorem"].values()), 4)
    entry["plan_mix"] = round_float(keyed(V.plan_mix(con_pool, cw, V.plan_rules(plan))))
    entry["revisions"] = revisions
    entry.update(weaknesses=state.weaknesses, new_focus=state_focus, new_theorem=state_theorem, smoke=state.smoke,
                 rejected=state.rejected, dropped=state.dropped, summaries=state.summaries)
    entry["status"] = "finished"
    entry["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    lap("write")
    print(json.dumps({k: entry.get(k) for k in ("round", "checkpoint", "plan_summary", "uniform_share", "carry_over",
                                                "select_vs_uniform")}, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
