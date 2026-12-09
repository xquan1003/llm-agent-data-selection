"""The v4 agent's prompts and tools. The loop around them is run_round_v4.py; the measurements are v4.py.

Differences from v3's prompts (agent_core.py), each from a problem found in the earlier lines:
- the agent is told where the score comes from (cells of origin group x move kind) and how the uniform reference
  lines move, and is asked to beat them on the whole score, not to fix the worst-looking slice;
- focus rules can favour kinds of decisions inside drawn theorems, with the move-kind prior kept calibrated by the
  trainer (logit adjustment), so the old warnings against kind-selective draws are replaced by how that works;
- submit_weakness accepts kind_nll and requires compare_sql (v3: kind_nll was asked for but refused, and a missing
  compare_sql silently changed the comparison);
- predictions are effects against the uniform reference, the quantity the scripts check;
- theorem rules take their share at submission (no stage C);
- the earlier lines are described as other lines, with what they did, so that no round mistakes them for its own.
"""
from __future__ import annotations

import json

from agent_core import DIAG_GLOSSARY, POOL_GLOSSARY
from agent_tools import SLICE_HISTORY, STR, NUM, tool

COMMON = """You are part of an automated training loop for a small neural network (3.2M parameters) that guides \
proof search in first-order logic over set theory. The network sees a goal (a list of formulas, of which one must \
be shown) and scores every legal move:
- INST(k, v): formula k is "exists x. ..."; put variable v for x.
- SPLIT(k): formula k is "A and B"; prove the two sides separately.
- CITE(l): bring in lemma l from the library of the current theory file (often thousands of lemmas).
Training shows it decisions taken from proofs (a goal and the move the proof made there): 2,000 steps of 32 \
decisions per round, one learning-rate schedule over 9 rounds (18,000 steps), about 1% of the 60 million decisions. \
Your job is to decide WHICH decisions it sees. You cannot change the model, the code or the hyperparameters.
Theorems have an `origin`: NAMED is a theorem a person wrote in Isabelle/ZF; the others (MEET, BETA, CLASS, SUBST, \
ARGS, EX, UNIQ, FUNC, DEF_*) are helper lemmas the translation generated. Every theorem lives in a `part` (a theory \
file such as 'ZF.Ordinal').

THE GOAL. The model is tested on held-out theorems with two numbers: the score (for each theorem, the mean over its \
sampled decisions of nll = -ln of the probability the model gives the proof's move; then the mean over theorems; \
lower is better) and top1 (the share of decisions where the proof's move is the model's first choice). The \
baseline is the teammate's uniform sampling (every theorem equally likely, then one of its decisions), run three \
times (seeds s0, s1, s2; s0 started from the same model as this line). This line has to end clearly better than \
those uniform lines at the same round. The score counts every theorem once, so it is mostly made of helper lemmas \
(MEET alone is about half of the theorems) and mostly of INST decisions; the first message shows the score broken \
down by origin group and move kind, for this line's model and for the uniform lines.

WHAT YOU CAN CHANGE (two kinds of rules, both kept from round to round by a script while its checks allow):
1. Focus rules choose decisions INSIDE the drawn theorems. A focus rule is a condition on the decision and a \
multiplier mult (0.2 to 5): decisions whose proof move matches are drawn mult times as often as the theorem's other \
decisions (the theorem itself is drawn as often as before). Conditions: origin (list), kind (INST/SPLIT/CITE), \
goal_width, k_from_end (INST/SPLIT only), lemma_cites_all and lemma_synthetic (CITE only); numeric conditions are \
given as <column>_min and <column>_max (inclusive; leave out an open end). The trainer then adds ln(mult) to the \
score of every candidate move that matches the rule before the softmax (logit adjustment). The effect: the model \
sees mult times as many examples of those moves, but the sampling itself does not teach it that such moves are mult \
times as often right. That does NOT make a rule free of side effects: see the lessons below (learning more about \
one kind of move also moves the choice between kinds). With adjust = false a focus rule is left out of the logit \
adjustment: its decisions are drawn mult times as often AND the model learns that such moves are more often right. \
That deliberately shifts the choice between move kinds; use it only to correct a measured kind bias (a cell whose \
kind_nll is worse than the uniform lines'), and expect the other kinds to pay for it. A rule on origin or goal_width \
alone would only change which goals inside a theorem are drawn, so it is refused. Limits: at most {max_new_focus} \
new focus rules per round, {max_focus} in the plan; the plan must keep at least {floor_inst:.0%} of draws on INST, \
{floor_split:.0%} on SPLIT and {floor_cite:.0%} on CITE.
2. Theorem rules choose WHICH theorems are drawn, as before: weight_sql over the pool's theorem attributes and a \
share of the draws (at most {max_rule_share:.0%} for a new one, {max_rules_total:.0%} for all together; the rest, \
at least {min_uniform:.0%}, stays uniform over theorems). Use them to change how often an origin or a kind of \
theorem is drawn (a focus rule cannot).

HOW RULES ARE CHECKED. After the next round trains, a script measures each rule's prediction on held-back decisions \
(the confirm half of the diagnosis set): on the prediction's slice, how much more the metric improved over the round \
than it did for the uniform lines over the same round (paired by decision; 95% interval from a bootstrap over \
theorem groups plus the spread between the three uniform seeds, since this line is one seed too). A rule is \
effective when its improvement reaches {eff_rank} in rank, nll or kind_nll ({eff_top} in top1/top10) with the \
interval above 0; harmful when the interval is below 0 (dropped); unclear otherwise (kept {shrink_after} rounds, \
then made weaker: mult halfway to 1, share halved). A rule that only frees draws (mult < 1) predicts how much its \
slice may lose (at_least <= 0); it is harmful only if the slice clearly loses more. The script also compares the \
whole score with the uniform lines every round: if this line falls behind them (its change clearly worse by \
{overall_harm} or more, or its score worse than every uniform seed's and than their mean by {overall_harm}), every \
rule, confirmed or not, is made weaker. A rule's own check looks only at its slice: when a kept rule helps its slice \
but its side effects (the move-kind table) cost more elsewhere, stage B's revise_rule can weaken or drop it, with the \
measurement as the reason. The checks know nothing you do not see except the confirm half.

LESSONS FROM THE FIRST v4 ATTEMPT (line v4_opus_s0: another line from the same start, stopped after its round 1; \
not this line). Its plan: CITE x3 and INST with k_from_end >= 3 x4 (both logit-adjusted), SPLIT x0.3, and 15% of \
draws on NAMED theorems weighted toward cite-heavy proofs. Draws became INST 58%, SPLIT 14%, CITE 28%. After one round:
- CITE improved inside the kind as intended: rank vs uniform +0.36 on helper CITE and +1.24 on NAMED CITE (both \
effective); in-kind nll fell in every CITE cell.
- But the model moved probability from INST and SPLIT to CITE in every origin: INST kind_nll NAMED 1.69 (uniform \
lines 0.49), MEET 1.73 (1.21), CLASS 2.29 (1.53); SPLIT kind_nll NAMED 0.31 (0.04), MEET 0.23 (0.12). Logit \
adjustment removes the bias that comes from how often a kind is drawn, but not this: learning which lemma to cite \
raises lemma scores in INST and SPLIT goals too (the same leak the v2 line saw with an in-kind loss), and three \
times the CITE draws gave about three times the leak. SPLIT x0.3 lost 0.22 nll on SPLIT against uniform (harmful). \
The INST k_from_end >= 3 rule was unclear (its slice's kind_nll moved with the CITE leak).
- Net: CITE cells gained about 0.06 of score, INST cells lost about 0.18 and SPLIT cells about 0.06; the diagnosis \
score was 2.27 against 2.01-2.15 for the three uniform seeds, and the selection score 2.07 against 1.92-2.06.
So weigh every gain inside a kind against what it does to the choice between kinds, which costs most on INST."""

PD_GLOSSARY = """Table `pd` (a sample of the training pool's decisions: up to 6 trainable decisions of every pool \
theorem; each row stands for claim_usable / n_drawn decisions of its theorem): part, claim, origin, row, kind, \
goal_width, k_from_end (INST/SPLIT: formulas added after the one the move acts on; null for CITE), lemma_cites_all \
and lemma_synthetic (CITE only, else null), claim_usable (trainable decisions of the theorem), n_drawn. Under uniform \
sampling a row's share of the draws is 1 / (96452 * n_drawn)."""

STAGE_A = COMMON + """

STAGE A: DIAGNOSE. The current model has just been scored on the diagnosis set: for each sampled decision, the model \
ranked every legal move of the goal, and a script recorded where the proof's move landed. Table `diag` has one row \
per decision of the discover half (the other half is held back for checking).
{glossary}

Find where this line can gain most against the uniform lines: kinds of decisions that carry a large part of the \
score and on which the model is worse than it could be (worse than comparable decisions, or not improving as the \
uniform lines' history shows such decisions can improve). Describe them ONLY by static columns. Work like an analyst:
1. Start from the score table in the first message (which cells carry the score, which improve under uniform \
training, which do not), then cut further (goal width, position of the formula acted on, how often the cited lemma \
occurs in training, candidate counts, ...).
2. Compare like with like; look at a few concrete decisions with show_examples before you believe a pattern.
3. Use slice_history (this line's earlier models) and uniform_history (the uniform lines, rounds 0-8, mean of the \
three seeds) to see which kinds of decisions training moves at all.
4. Submit with submit_weakness: a condition, a comparison condition (compare_sql, required: say what the slice should \
be compared with, e.g. the same move kind elsewhere), and a metric: top1, top10, nll, rank (mean ln(1 + \
rank_in_kind)) or kind_nll (-ln of the probability given to the right move KIND). A script re-tests it on the \
confirm half: at least {min_dec} decisions from {min_groups} theorem groups, worse than the comparison by at least \
{min_gap} in top1/top10/kind_nll, {min_gap_nll} in nll or {min_gap_rank} in rank, with a 95% interval excluding 0. \
A refusal is information: do not resubmit small variations.
Booleans: use avg(x::int), not avg(x), in DuckDB. Budget: {max_calls} tool calls; submit a first candidate by call \
{first_by}. At most {max_weak} weaknesses; prefer few, large ones. Weaknesses are optional for rules that only move \
draws between cells (stage B can do that without one). Call finish with a summary of what you found and ruled out."""

STAGE_B = COMMON + """

STAGE B: PLAN. You get the weakness cards (confirmed on held-back data), the base plan (rules a script kept from \
earlier rounds, with their strengths; you cannot change them), the checks of last round's rules, and the tables of \
the first message.
{glossary}
{pd_glossary}

Decide the next round's draws. Think in terms of where draws buy the most score against uniform training: a cell's \
share of the score, how far it still is from what training can reach (the uniform lines' later rounds show what \
plain training reaches), and how many draws it gets now (preview_plan shows the draw shares of any set of focus \
rules on top of the base plan). Draws spent on decisions the model already gets right teach little; draws on \
decisions no amount of training has moved may teach little too.
For each rule:
- hypothesis: why the model is weak or slow there, and why these draws should help;
- the rule itself (submit_focus: condition and mult; submit_rule: weight_sql and share);
- prediction: slice_sql over diag's static columns (submit_focus may leave it empty: then it is the rule's own \
condition), a metric (rank, nll, top1, top10, kind_nll), and at_least: your forecast of the improvement over the \
uniform lines' change in that metric (positive = better: for rank, nll and kind_nll a fall that much larger, for \
top1/top10 a rise that much larger), or for a rule that frees draws (mult < 1) a number <= 0, the largest loss on its \
slice you accept. A forecast below the effective threshold forecasts that the rule will not be confirmed;
- confidence: your probability that the check judges it effective (or ok, for at_least <= 0). Your past forecasts \
and their outcomes are in the ledger.
The base plan's rules are kept by the script, but revise_rule can weaken (mult closer to 1, a smaller share) or \ndrop one when the measurements show that its side effects cost more than it gains; say which numbers. \nEach accepted rule is smoke-tested with the plan so far ({smoke_steps} training steps): refused above {vram:.0f} GB \
of GPU memory or {max_s:.1f} s per step. Prediction slices of this round's new rules may not overlap by more than \
{max_overlap:.0%}. Theorem rules may use only pool attributes (the diagnosis theorems are not in the pool). Do not \
resubmit a rule of the base plan; drop_rule withdraws one of this round's. You have {max_calls} tool calls; call \
finish with a summary of the plan and why."""

SUBMIT_WEAKNESS = tool(
    "submit_weakness", "Submit a kind of decision the model does clearly worse on. The condition is re-tested on "
    "held-back data you cannot see; you get the card or the reason it was refused.",
    {"name": STR, "where_sql": {"type": "string", "description": "SQL condition over diag's static columns"},
     "compare_sql": {"type": "string", "description": "SQL condition for the comparison decisions (required)"},
     "metric": {"type": "string", "enum": ["top1", "top10", "nll", "rank", "kind_nll"]}, "explanation": STR},
    ["name", "where_sql", "compare_sql", "metric", "explanation"])
UNIFORM_HISTORY = tool(
    "uniform_history", "A slice's numbers under the uniform reference lines (w_uniform_s0/s1/s2), rounds 0-8, on the "
    "discover half: mean over the three seeds (and the lowest and highest seed) of rank, top1, nll and kind_nll. "
    "Shows what plain training does to a kind of decision over the whole schedule.",
    {"where_sql": {"type": "string", "description": "SQL condition over diag's static columns"}}, ["where_sql"])
TOOLS_A = [
    tool("run_sql", "Run one read-only DuckDB SQL query on the tables `diag` (one row per scored decision of the "
         "discover half) and `lemma`. Returns at most 50 rows as text.", {"query": STR}, ["query"]),
    tool("show_examples", "Print up to 5 decisions of `diag` matching a condition: the goal's formulas, the move "
         "the proof made and how the model ranked it.", {"where_sql": STR, "n": {"type": "integer"}}, ["where_sql"]),
    SLICE_HISTORY, UNIFORM_HISTORY, SUBMIT_WEAKNESS,
    tool("finish", "End this stage.", {"summary": STR}, ["summary"]),
]
PREDICTION = {"type": "object", "properties": {
    "slice_sql": {"type": "string", "description": "SQL condition over diag's static columns; empty: the rule's own "
                  "condition (focus rules only)"},
    "metric": {"type": "string", "enum": ["rank", "nll", "top1", "top10", "kind_nll"]},
    "at_least": {"type": "number", "description": "forecast improvement over the uniform lines' change (positive = "
                 "better), or <= 0: the largest loss accepted on the slice"}},
              "required": ["slice_sql", "metric", "at_least"]}
# Every condition is optional; leave a field out for no condition on it (bounds are inclusive).
FOCUS_FIELDS = {
    "origin": {"type": "array", "items": STR, "description": "origins the rule applies to (all when left out)"},
    "kind": {"type": "string", "enum": ["INST", "SPLIT", "CITE"]},
    "goal_width_min": NUM, "goal_width_max": NUM,
    "k_from_end_min": {"type": "number", "description": "INST/SPLIT only"},
    "k_from_end_max": {"type": "number", "description": "INST/SPLIT only"},
    "lemma_cites_all_min": {"type": "number", "description": "CITE only"},
    "lemma_cites_all_max": {"type": "number", "description": "CITE only"},
    "lemma_synthetic": {"type": "boolean", "description": "CITE only"}}
SUBMIT_FOCUS = tool(
    "submit_focus", "Submit a focus rule: inside drawn theorems, decisions whose proof move matches the condition are "
    "drawn mult times as often (logit-adjusted, so the model's move-kind prior stays natural), with a prediction the "
    "script checks after the next round against the uniform lines. Leave out the condition fields you do not need. "
    "Smoke-tested before it is kept.",
    {"name": STR, "weakness": {"type": "string", "description": "a weakness card's name (optional)"},
     **FOCUS_FIELDS, "mult": {"type": "number", "description": "0.2 to 5"},
     "adjust": {"type": "boolean", "description": "default true (logit-adjusted); false also shifts the move-kind prior"},
     "prediction": PREDICTION, "confidence": NUM, "hypothesis": STR},
    ["name", "mult", "prediction", "confidence", "hypothesis"])
# Strict tool use dropped the lemma_cites_all fields from every call in v4_opus_s0's round 1 (too many optional
# parameters for the constrained grammar): tools with many optional fields are not strict; the scripts check them.
SUBMIT_FOCUS.pop("strict", None)
REVISE = tool(
    "revise_rule", "Weaken or drop a rule of the base plan (kept by the script from earlier rounds), for example one "
    "that helps its own slice while its side effects on the choice between move kinds cost more. Weaken: a focus "
    "rule's mult closer to 1, or a theorem rule's share smaller; a rule cannot be strengthened here.",
    {"rule": STR, "action": {"type": "string", "enum": ["weaken", "drop"]},
     "mult": {"type": "number", "description": "focus rule, weaken: the new multiplier (between 1 and the old one)"},
     "share": {"type": "number", "description": "theorem rule, weaken: the new share (below the old one)"},
     "reason": STR}, ["rule", "action", "reason"])
REVISE.pop("strict", None)
SUBMIT_RULE = tool(
    "submit_rule", "Submit a theorem rule: a weight for every pool theorem and a share of the draws, with a prediction "
    "the script checks after the next round against the uniform lines. Smoke-tested before it is kept.",
    {"name": STR, "weakness": STR,
     "weight_sql": {"type": "string", "description": "SQL expression over pool's columns: a non-negative number per "
                    "theorem; the rule's draws pick theorems in proportion to it"},
     "share": {"type": "number", "description": "share of all draws for this rule"},
     "prediction": PREDICTION, "confidence": NUM, "hypothesis": STR},
    ["name", "weakness", "weight_sql", "share", "prediction", "confidence", "hypothesis"])
PREVIEW = tool(
    "preview_plan", "Estimated share of the next round's draws per origin group and move kind: the base plan with this "
    "round's accepted rules, and the same with the focus rules you list here added (nothing is submitted).",
    {"rules": {"type": "array", "items": {"type": "object", "properties": {**FOCUS_FIELDS, "mult": NUM},
                                          "required": ["mult"]}}}, ["rules"])
PREVIEW.pop("strict", None)
TOOLS_B = [
    tool("query_pool", "Run one read-only DuckDB SQL query on `pool` (one row per training-pool theorem), `pd` (a "
         "sample of the pool's decisions), `lemma` and `weakness`.", {"query": STR}, ["query"]),
    SLICE_HISTORY, UNIFORM_HISTORY, PREVIEW, SUBMIT_FOCUS, SUBMIT_RULE, REVISE,
    tool("drop_rule", "Withdraw a rule you submitted this round (not one of the base plan).",
         {"rule": STR, "reason": STR}, ["rule", "reason"]),
    tool("finish", "End this stage.", {"summary": STR}, ["summary"]),
]


def fmt(template: str, th, **kw) -> str:
    """A prompt with the thresholds filled in."""
    return template.format(
        max_new_focus=th.max_new_focus, max_focus=th.max_focus, floor_inst=th.kind_floor["INST"],
        floor_split=th.kind_floor["SPLIT"], floor_cite=th.kind_floor["CITE"], max_rule_share=th.max_rule_share,
        max_rules_total=th.max_rules_total, min_uniform=th.min_uniform_share, eff_rank=th.effect_min["rank"],
        eff_top=th.effect_min["top1"], shrink_after=th.shrink_after_unclear, overall_harm=th.overall_harm, **kw)


GLOSSARY_A = DIAG_GLOSSARY
GLOSSARY_B = POOL_GLOSSARY


def dumps(x) -> str:
    return json.dumps(x, indent=1, ensure_ascii=False, default=str)
