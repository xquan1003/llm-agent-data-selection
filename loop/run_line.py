"""Runs a whole line of rounds, one run_round.py call per round, and stops at the first sign of trouble.

    python loop/run_line.py --run runs/v2_opus_s0 --m0 runs/m0_teammate_v03_s0/model.pt --model claude-opus-5-5

Rounds 0 .. --last (default 8: 2,000 + 8 x 2,000 steps, the agreed protocol). Every round but the last trains,
scores, checks the rules and runs the agent (--llm anthropic); the last round only trains, scores and checks
(its plan would train nothing). A round already finished in the ledger (with the agent, where it needs one) is
skipped, so the same command resumes a stopped line.

Stops when run_round.py fails, when a round is not marked finished, when an agent stage reports an API error
(the round would otherwise fall back to the base plan without telling anyone), when the agent's spending
passes --max-usd, or when a round's model gets fewer selection-set decisions right (top1 among all moves) than
round 0's by more than --max-drop-all overall or --max-drop-named on hand-written theorems. Each round's output goes to runs/<run>/round<r>.out; one line per round to runs/<run>/line.log
("round r done ...", or "stopped: ..." / "line finished"), which a watcher can wait on.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def entry_of(run: Path, r: int) -> dict | None:
    f = run / "ledger.json"
    if not f.exists():
        return None
    return next((x for x in json.loads(f.read_text(encoding="utf-8"))["rounds"] if x["round"] == r), None)


def spent(run: Path) -> float:
    f = run / "ledger.json"
    if not f.exists():
        return 0.0
    return sum(float(((x.get("llm") or {}).get("cost_usd")) or 0) for x in json.loads(f.read_text(encoding="utf-8"))["rounds"])


def hit_rates(select: dict) -> dict:
    """top1 among all moves on the selection set: over every decision, and over hand-written (NAMED) theorems."""
    out = {}
    for key, rows in (("all", select["by_kind"]), ("named", select["by_kind_named"])):
        n = sum(x["n"] for x in rows)
        out[key] = sum(x["top1"] * x["n"] for x in rows) / n if n else float("nan")
    return out


def regression(e: dict, e0: dict, max_drop_all: float, max_drop_named: float) -> str | None:
    """Why the line should stop after round e, or None: the share of decisions the model gets right (top1 among
    all moves, selection set) fell below round 0's by more than the limits."""
    if not e.get("select") or not e0.get("select"):
        return None
    now, start = hit_rates(e["select"]), hit_rates(e0["select"])
    bad = [f"{k} top1 {start[k]:.3f} -> {now[k]:.3f}" for k, lim in (("all", max_drop_all), ("named", max_drop_named))
           if now[k] < start[k] - lim]
    return "; ".join(bad) or None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--m0", type=Path, required=True, help="round 0's checkpoint (the first steps of the schedule)")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--last", type=int, default=8, help="the last round (trains, scores, checks; no agent)")
    ap.add_argument("--max-usd", type=float, default=25.0, help="stop before a round once the agent spent this much")
    ap.add_argument("--samples", default="", help="passed to run_round (diagnosis sample suffix; '' = all parts)")
    ap.add_argument("--select-samples", default="_fast")
    ap.add_argument("--max-drop-all", type=float, default=0.01,
                    help="stop when top1 over all selection-set decisions falls this far below round 0's")
    ap.add_argument("--max-drop-named", type=float, default=0.02,
                    help="stop when top1 over the hand-written theorems' decisions falls this far below round 0's")
    ap.add_argument("--runner", default="run_round.py",
                    help="the per-round script in loop/: run_round.py (v3) or run_round_v4.py")
    ap.add_argument("--m0-diag", type=Path, help="round 0: reuse this evaluation table of --m0 (--diag-table)")
    ap.add_argument("--m0-select", type=Path, help="round 0: reuse these selection totals of --m0 (v4 --select-json)")
    a = ap.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    log = a.run / "line.log"
    env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=str(ROOT / "loop" / "nowmi"))

    def say(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    say(f"line {a.run}: rounds 0-{a.last}, m0 {a.m0}, agent {a.model}, limit ${a.max_usd}")
    for r in range(a.last + 1):
        agent = r < a.last
        e = entry_of(a.run, r)
        if e and e.get("status") == "finished" and (not agent or "llm" in e):
            say(f"round {r} already finished, skipped")
            continue
        if spent(a.run) > a.max_usd:
            say(f"stopped: the agent has spent ${spent(a.run):.2f} (limit ${a.max_usd}) before round {r}")
            return
        cmd = [sys.executable, "-u", str(ROOT / "loop" / a.runner), "--run", str(a.run), "--round", str(r),
               "--llm", "anthropic" if agent else "none", "--samples", a.samples, "--select-samples", a.select_samples]
        if agent:
            cmd += ["--model", a.model, "--effort", a.effort]
        if r == 0:
            cmd += ["--m0", str(a.m0)]
            if a.m0_diag:
                cmd += ["--diag-table", str(a.m0_diag)]
            if a.m0_select:
                cmd += ["--select-json", str(a.m0_select)]
        say(f"round {r} started")
        t0 = time.time()
        with (a.run / f"round{r}.out").open("w", encoding="utf-8") as f:
            rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        e = entry_of(a.run, r)
        if rc != 0 or not e or e.get("status") != "finished":
            say(f"stopped: round {r} failed (exit {rc}, status {e and e.get('status')}); see {a.run / f'round{r}.out'}")
            return
        errors = {s: v["error"] for s, v in (e.get("agent_stages") or {}).items() if v.get("error")}
        if errors:
            say(f"stopped: round {r}'s agent had API errors {errors}; its plan fell back to the base plan")
            return
        plan = e.get("plan") or {}
        if "focus" in plan:  # v4: focus rules (multipliers) and theorem rules (shares)
            rules = {**{k: (v.get("status"), "x" + str(round(v["mult"], 2))) for k, v in plan["focus"].items()},
                     **{k: (v.get("status"), round(v["share"], 3)) for k, v in plan.get("theorem", {}).items()}}
        else:
            rules = {k: (v["status"], round(v["share"], 3)) for k, v in plan.items()}
        checks = {k: c["verdict"] for k, c in (e.get("checks") or {}).items()}
        hits = {k: round(v, 4) for k, v in hit_rates(e["select"]).items()} if e.get("select") else None
        say(f"round {r} done in {round((time.time() - t0) / 60)} min: score {e['diag_confirm']['score']:.4f}, "
            f"select {(e.get('select') or {}).get('score')}, select top1 {hits}, checks {checks}, plan {rules}, "
            f"kind check harmed {(e.get('kind_check') or {}).get('harmed')}, repair {e.get('repair')}, "
            f"rollback {e.get('rollback')}, select minus uniform mean "
            f"{(e.get('select_vs_uniform') or {}).get('ours_minus_uniform_mean')}, spent ${spent(a.run):.2f}")
        e0 = entry_of(a.run, 0)
        why = regression(e, e0, a.max_drop_all, a.max_drop_named) if r > 0 and e0 else None
        if why:
            say(f"stopped: round {r}'s model gets fewer decisions right than round 0's ({why}); "
                f"its plan is in the ledger but has not been trained")
            return
    say("line finished")


if __name__ == "__main__":
    main()
