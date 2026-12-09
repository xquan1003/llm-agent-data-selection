#!/usr/bin/env python3
"""Show what the LLM agent did in one round of one training line, from that line's ledger.

Read-only, standard library only:

    python3 scripts/demo_agent_round.py                 # Hard-Negative line (v5), round 0
    python3 scripts/demo_agent_round.py v5_opus_s0 2    # any line in runs/, any round

It prints the weaknesses the agent confirmed, the rules it wrote (with forecasts), the script's verdicts on last
round's rules, the selection-set score against the three uniform lines, and the API cost. The full agent
transcripts are in runs/<line>/round<r>/stage_a.json and stage_b.json.
"""
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
line = sys.argv[1] if len(sys.argv) > 1 else "v5_opus_s0"
rnd = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ledger = json.load(open(ROOT / "runs" / line / "ledger.json", encoding="utf-8"))
r = next(x for x in ledger["rounds"] if x.get("round") == rnd)
wrap = lambda s, n=4: textwrap.fill(str(s), 110, initial_indent=" " * n, subsequent_indent=" " * n)

print(f"== {line}, round {rnd} ({r.get('status')})")
sel, uni = (r.get("select_vs_uniform") or {}).get("ours"), (r.get("select_vs_uniform") or {}).get("uniform")
if sel and uni:
    print(f"selection score {sel['score']:.3f}; uniform seeds " + " / ".join(f"{u['score']:.3f}" for u in uni))
elif (r.get("select") or {}).get("score") is not None:  # Theorem-Rule line (older ledger format)
    print(f"selection score {r['select']['score']:.3f}")

print("\n-- script verdicts on last round's rules")
for name, ch in (r.get("checks") or {}).items():
    print(f"  {name}: {ch.get('verdict')}  ({ch.get('why', '')})")

print("\n-- weaknesses the agent confirmed (re-tested on the held-back half)")
for name, w in (r.get("weaknesses") or {}).items():
    conf = w.get("confirm") or {}
    gap, ci = conf.get("gap"), conf.get("gap_ci95")
    print(f"  * {name}")
    if gap is not None:
        print(f"    slice {conf['slice']['value']:.2f} vs comparison {conf['rest']['value']:.2f} "
              f"({w.get('metric')}), gap {gap:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]")
    print(wrap(w.get("explanation", "")[:600]))

print("\n-- new rules and their forecasts")
for kind in ("new_focus", "new_theorem", "rules"):  # "rules": Theorem-Rule line (older ledger format)
    for name, rule in (r.get(kind) or {}).items():
        pr = rule.get("prediction", {})
        how = rule.get("condition_sql") or rule.get("weight_sql")
        print(f"  * {name} [{kind[4:] if kind.startswith('new_') else 'theorem'}] mult={rule.get('mult', '-')} adjust={rule.get('adjust', '-')}  where: {how}")
        print(f"    forecast: {pr.get('metric')} improves by >= {pr.get('at_least')} on {pr.get('slice_sql')}"
              f" (confidence {rule.get('confidence')})")
        print(wrap(rule.get("hypothesis", "")[:500]))

llm = r.get("llm") or {}
print(f"\nagent: {llm.get('model')}, cost ${llm.get('cost_usd', 0):.2f} this round")
