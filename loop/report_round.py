"""Writes a readable record of one agent round and of the training round that used its plan.

    python loop/report_round.py --run runs/haiku_s0 --round 0

reads runs/<run>/ledger.json, round<r>/stage_*.json, round<r>/weights.tsv.gz and the training sample logs, and
writes runs/<run>/report_round<r>.md:
  1. what the agent did, call by call (its thinking summary, each tool call, the script's answer);
  2. what the checks accepted and refused: weakness cards, rules, pilots, allocation, the weights it produced;
  3. how training actually drew decisions under the plan, against the previous round's draws;
  4. the model before and after on the confirm half, and each prediction's check;
  5. tokens and cost.
Every number comes from the files the loop wrote; nothing is recomputed from the model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import common  # noqa: F401  (paths)
import db
from common import TABLES

KIND = "case move when 1 then 'INST' when 2 then 'CITE' when 3 then 'CUT' when 4 then 'SPLIT' end"


def cut(s, n: int) -> str:
    s = s if isinstance(s, str) else json.dumps(s, ensure_ascii=False)
    s = s.replace("\n", " ⏎ ")
    return s if len(s) <= n else s[:n] + f" …(+{len(s) - n} chars)"


def md_table(rows: list[dict]) -> str:
    if not rows:
        return "(none)\n"
    keys = list(rows[0])
    fmt = lambda x: f"{x:.3f}" if isinstance(x, float) else ("" if x is None else str(x))
    return "\n".join(["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
                     + ["| " + " | ".join(fmt(r.get(k)) for k in keys) + " |" for r in rows]) + "\n"


def transcript_md(path: Path) -> str:
    if not path.exists():
        return "(stage not run)\n"
    t = json.loads(path.read_text(encoding="utf-8"))
    out = [f"model `{t.get('model')}`, {t.get('tool_calls')} tool calls, {t.get('seconds')} s, "
           f"cost ≈ ${t.get('cost_usd')}" + (f", **error**: {t['error']}" if t.get("error") else "") + "\n"]
    n = 0
    for e in t["log"]:  # older transcripts have no turn or call numbers
        if "thinking" in e:
            out.append(f"- *turn {e.get('turn', '?')} thinking*: {cut(e['thinking'], 900)}")
        if "say" in e:
            out.append(f"- *turn {e.get('turn', '?')} says*: {cut(e['say'], 600)}")
        if "tool" in e:
            n += 1
            out.append(f"- **call {e.get('call', n)}** `{e['tool']}` {cut(e['input'], 700)}\n  - → {cut(e['result'], 900)}")
        if "script_error" in e:
            out.append(f"- **script error**: {e['script_error']}")
        if "note_to_model" in e:
            out.append(f"- *script note to the model*: {e['note_to_model']}")
        if "error" in e and "tool" not in e:
            out.append(f"- **API error**: {e['error']}")
    return "\n".join(out) + "\n"


def checks_table(checks: dict) -> str:
    """One row per rule: its verdict and the paired change of mean ln(1 + rank_in_kind) on the confirm half."""
    rows = []
    for k, c in checks.items():
        e, s, g = c["effect"], c.get("since_confirmed"), c.get("guard")
        ci = lambda x: str([round(v, 2) for v in x["ci95"]]) if x and x.get("ci95") else ""
        rows.append({"rule": k, "status": c["status"], "share": c["share"], "confidence": c.get("confidence"),
                     "verdict": c["verdict"],
                     "slice_change": e["target"].get("change"), "comparison_change": e["comparison"].get("change"),
                     "effect": e["effect"], "ci95": ci(e), "n": e["target"]["decisions"],
                     "since_confirmed": s["effect"] if s else None, "since_ci95": ci(s),
                     "guard_change": g["change"] if g else None, "why": cut(c["why"], 200)})
    return md_table(rows) + ("`effect` = change of the slice minus change of its comparison decisions (mean "
                             "ln(1 + rank_in_kind), negative is better); `since_confirmed` = the same from the model "
                             "at which a confirmed rule was confirmed.\n")


def draws(con, samples: Path, weights: Path | None) -> list[dict]:
    """Training draws by origin and move kind; with a weights file, also the share from up-weighted claims."""
    w = (f"left join (select part, claim, weight from read_csv('{weights}', delim='\t', header=true)) w using (part, claim)"
         if weights else "")
    q = f"""
        select c.origin = 'NAMED' as named, {KIND} as kind, count(*) n
               {', avg((w.weight > 1)::double) from_upweighted' if weights else ''}
        from '{samples}' s join '{TABLES / 'claims.parquet'}' c using (part, claim) {w}
        group by 1, 2 order by 1, 2"""
    rows = db.dicts(con, q)
    total = sum(r["n"] for r in rows)
    for r in rows:
        r["share"] = r["n"] / total
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--round", type=int, required=True, help="the agent round; round+1 trained with its plan")
    a = ap.parse_args()
    ledger = json.loads((a.run / "ledger.json").read_text(encoding="utf-8"))
    by_round = {r["round"]: r for r in ledger["rounds"]}
    r0, r1 = by_round[a.round], by_round.get(a.round + 1)
    rd = a.run / f"round{a.round}"
    con = db.connect()
    md = [f"# Round {a.round} of `{a.run.name}`: what the agent did and what came of it\n",
          f"Agent: {json.dumps(r0.get('llm', {}), ensure_ascii=False)}\n",
          f"Model diagnosed: `{r0['checkpoint']}`; diagnosis table `{r0.get('diag_table')}`.\n",
          "## 1. The agent, call by call\n"]
    for s, title in (("a", "Stage A: diagnose"), ("b", "Stage B: rules and pilots"), ("c", "Stage C: allocate")):
        md += [f"### {title}\n", transcript_md(rd / f"stage_{s}.json")]

    md.append("## 2. What the checks accepted\n")
    if r0.get("checks"):
        md.append("### The script's checks of the rules this round's model was trained with\n")
        md.append(checks_table(r0["checks"]))
    if "base_plan" in r0:
        md.append("### The base plan: rules the script carried over (the agent could not change these)\n")
        md.append(md_table([{"rule": k, **{x: v[x] for x in ("status", "share", "since", "slice_sql")}}
                            for k, v in r0["base_plan"].items()]))
        md.append("\n".join(f"- {n}" for n in r0.get("carry_over", [])) + "\n")
    if r0.get("smoke"):
        md.append("### Smoke tests of new rules\n")
        md.append(md_table([{"rule": k, **{x: v.get(x) for x in ("ok", "gpu_peak_gb", "s_per_step",
                                                                  "baseline_s_per_step", "seconds", "why")}}
                            for k, v in r0["smoke"].items()]))
    md.append("### Weakness cards (numbers from the confirm half)\n")
    md.append(md_table([{"name": k, "where_sql": v["where_sql"], "metric": v["metric"],
                         "slice": v["confirm"]["slice"]["value"], "decisions": v["confirm"]["slice"]["decisions"],
                         "groups": v["confirm"]["slice"]["groups"], "comparison": v["confirm"]["rest"]["value"],
                         "gap": v["confirm"]["gap"], "ci95": str([round(x, 3) for x in v["confirm"]["gap_ci95"]])}
                        for k, v in r0.get("weaknesses", {}).items()]))
    md.append("### Refused submissions\n")
    md.append(md_table([{"stage": x["stage"], "submitted": cut(x["input"], 300), "why": cut(x["why"], 300)}
                        for x in r0.get("rejected", [])]))
    md.append("### Rules\n")
    md.append(md_table([{"name": k, "weakness": v["weakness"], "weight_sql": v["weight_sql"],
                         "confidence": v.get("confidence"),
                         "hypothesis": cut(v["hypothesis"], 400), "prediction": cut(v["prediction"], 300),
                         **v["pool"]} for k, v in r0.get("rules", {}).items()]))
    if r0.get("dropped"):
        md.append("### Dropped rules\n")
        md.append(md_table([{"rule": d["rule"], "reason": cut(d["reason"], 400), "weight_sql": d["card"]["weight_sql"]}
                            for d in r0["dropped"]]))
    md.append("### Pilots\n")
    for k, p in r0.get("pilots", {}).items():
        md.append(f"**{k}** ({p['steps']} steps, metric {p['metric']}, slice `{p['slice_sql']}`):\n")
        md.append(md_table([{"model": lab, "target": p[lab]["target"]["value"], "target_n": p[lab]["target"]["decisions"],
                             "rest": p[lab]["rest"]["value"], "rest_n": p[lab]["rest"]["decisions"],
                             **({"guard": p[lab]["guard"]["value"], "guard_n": p[lab]["guard"]["decisions"]}
                                if "guard" in p[lab] else {})}
                            for lab in ("before", "rule", "uniform")]))
    md.append(f"### Allocation\n\n```\n{json.dumps(r0.get('allocation'), indent=1, ensure_ascii=False)}\n```\n")
    md.append(f"Weights file: {json.dumps(r0.get('weights_info'))}\n")
    md.append(f"Stage summaries the agent wrote:\n\n```\n{json.dumps(r0.get('summaries', {}), indent=1, ensure_ascii=False)}\n```\n")

    if r1:
        md.append(f"## 3. How round {a.round + 1} drew its training decisions\n")
        before = Path(r0["checkpoint"]).parent / "samples.parquet"
        after = Path(r1["checkpoint"]).parent / "samples.parquet"
        wfile = Path(r0["weights"]) if r0.get("weights") else None
        plan = lambda alloc: ("uniform" if not alloc or not alloc.get("rules") else
                              f"uniform {alloc['uniform_share']}, " + ", ".join(f"{k} {v}" for k, v in alloc["rules"].items()))
        if before.exists():
            md += [f"The training that made the diagnosed model "
                   f"({plan(by_round.get(a.round - 1, {}).get('allocation'))}):\n", md_table(draws(con, before, wfile))]
        if after.exists():
            md += [f"Round {a.round + 1}, trained with this round's plan ({plan(r0.get('allocation'))}):\n",
                   md_table(draws(con, after, wfile))]
        md.append("`from_upweighted` is the share of draws from theorems this round's weights put above 1.\n")
        md.append(f"## 4. The model before and after (confirm half)\n")
        rows = []
        for key, label in (("by_kind", "all"), ("by_kind_named", "NAMED")):
            old = {x["kind"]: x for x in r0["diag_confirm"][key]}
            for x in r1["diag_confirm"][key]:
                o = old.get(x["kind"], {})
                rows.append({"theorems": label, "kind": x["kind"], "n": x["n"], "top1_before": o.get("top1"),
                             "top1_after": x["top1"], "top10_before": o.get("top10"), "top10_after": x["top10"],
                             "median_rank_before": o.get("median_rank"), "median_rank_after": x["median_rank"]})
        md.append(md_table(rows))
        score = (f"Score (mean over theorems of mean nll; lower is better): confirm {r0['diag_confirm']['score']:.4f} → "
                 f"{r1['diag_confirm']['score']:.4f}; NAMED {r0['diag_confirm']['score_named']:.4f} → "
                 f"{r1['diag_confirm']['score_named']:.4f}")
        if "select" in r0 and "select" in r1:
            score += f"; selection set {r0['select']['score']:.4f} → {r1['select']['score']:.4f}"
        md.append(score + f". Rollback: {r1.get('rollback')}.\n")
        if r1.get("checks"):
            md.append("### The script's checks (these decide whether a rule stays)\n")
            md.append(checks_table(r1["checks"]))
            md.append("\n".join(f"- {n}" for n in r1.get("carry_over", [])) + "\n")
            if r1.get("calibration"):
                import agent_tools as T
                md.append(f"The agent's record of confidence: {T.calibration_text(r1['calibration'], T.Thresholds())}\n")
        md.append("### Predictions (the agent's own forecasts)\n")
        md.append(md_table([{"rule": k, "slice_sql": v["slice_sql"], "metric": v["metric"],
                             "before": v["before"]["value"], "predicted_at_least": v["predicted_at_least"],
                             "measured": v["measured"]["value"], "n": v["measured"]["decisions"], "held": v["held"],
                             "guard": cut(v.get("guard", ""), 200)} for k, v in r1.get("predictions", {}).items()]))
    md.append("## 5. Time and cost\n")
    md.append(f"Seconds per step of round {a.round}: {json.dumps(r0.get('seconds'))}\n")
    if r1:
        md.append(f"Seconds per step of round {a.round + 1}: {json.dumps(r1.get('seconds'))}\n")
    md.append(f"LLM usage: {json.dumps(r0.get('agent_stages', {}), ensure_ascii=False)}\n")
    out = a.run / f"report_round{a.round}.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
