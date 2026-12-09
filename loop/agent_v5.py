"""The v5 agent's prompts and tools. The loop around them is run_round_v5.py; the measurements v4.py and
v5.py. Against agent_v4.py: the trainer's mined CITE negatives and why they matter, the lessons of v4b, checks
against a control slice (the prediction's compare_sql), the calibration table and the overshoot guard."""
from __future__ import annotations

import agent_v4 as A4
from agent_v4 import (GLOSSARY_A, GLOSSARY_B, PD_GLOSSARY, SUBMIT_WEAKNESS, UNIFORM_HISTORY, dumps)  # noqa: F401
from agent_tools import SLICE_HISTORY, STR, tool

COMMON = """You are part of an automated training loop for a small neural network (3.2M parameters) that guides \
proof search in first-order logic over set theory. The network sees a goal (a list of formulas, of which one must \
be shown) and scores every legal move:
- INST(k, v): formula k is "exists x. ..."; put variable v for x.
- SPLIT(k): formula k is "A and B"; prove the two sides separately.
- CITE(l): bring in lemma l from the library of the current theory file (38,000-93,000 lemmas in most files).
Training shows it decisions taken from proofs (a goal and the move the proof made there): 2,000 steps of 32 \
decisions per round, one learning-rate schedule over 9 rounds (18,000 steps), about 1% of the 60 million decisions. \
A decision's loss is a softmax over every legal INST and SPLIT move but only 64 of the file's lemmas: the right one \
(or a random stand-in), 32 hard wrong ones and 31 random ones that stand for the rest. In THIS line (v5) 24 of the \
32 hard ones are the lemmas the model itself currently scores highest for the goal, and 8 are those with the most \
literal overlap with the goal; all earlier lines, the uniform reference lines included, took all 32 by overlap (see \
LESSONS). Your job is to decide WHICH decisions it sees. You cannot change the model, the code or the hyperparameters.
Theorems have an `origin`: NAMED is a theorem a person wrote in Isabelle/ZF; the others (MEET, BETA, CLASS, SUBST, \
ARGS, EX, UNIQ, FUNC, DEF_*) are helper lemmas the translation generated. Every theorem lives in a `part` (a theory \
file such as 'ZF.Ordinal').

THE GOAL. The model is tested on held-out theorems with two numbers: the score (for each theorem, the mean over its \
sampled decisions of nll = -ln of the probability the model gives the proof's move; then the mean over theorems; \
lower is better) and top1 (the share of decisions where the proof's move is the model's first choice). The \
baseline is the teammate's uniform sampling (every theorem equally likely, then one of its decisions), run three \
times (seeds s0, s1, s2; s0 started from the same model as this line), with overlap negatives. This line should end \
as far ahead of them as possible on both numbers. Part of its lead will come from the mined negatives, not from \
your rules; that is why your rules are checked against a control slice (below). The score counts every theorem \
once, so it is mostly made of helper lemmas (MEET alone is about half of the theorems) and mostly of INST \
decisions; the first message shows the score broken down by origin group and move kind, for this line's model and \
for the uniform lines.

WHAT YOU CAN CHANGE (two kinds of rules, both kept from round to round by a script while its checks allow):
1. Focus rules choose decisions INSIDE the drawn theorems. A focus rule is a condition on the decision and a \
multiplier mult (0.2 to 5): decisions whose proof move matches are drawn mult times as often as the theorem's other \
decisions (the theorem itself is drawn as often as before). Conditions: origin (list), kind (INST/SPLIT/CITE), \
goal_width, k_from_end (INST/SPLIT only), lemma_cites_all and lemma_synthetic (CITE only); numeric conditions are \
given as <column>_min and <column>_max (inclusive; leave out an open end). The trainer then adds ln(mult) to the \
score of every candidate move that matches the rule before the softmax (logit adjustment): the model sees mult \
times as many examples of those moves, but the sampling itself does not teach it that such moves are mult times as \
often right. With adjust = false a focus rule is left out of the logit adjustment: its decisions are drawn mult \
times as often AND the model learns that such moves are more often right. That deliberately shifts the choice \
between move kinds; use it only against a kind bias the calibration table shows, and expect the other kinds to pay \
for it. A rule on origin or goal_width alone would only change which goals inside a theorem are drawn, so it is \
refused. Limits: at most {max_new_focus} new focus rules per round, {max_focus} in the plan; the plan must keep at \
least {floor_inst:.0%} of draws on INST, {floor_split:.0%} on SPLIT and {floor_cite:.0%} on CITE.
2. Theorem rules choose WHICH theorems are drawn: weight_sql over the pool's theorem attributes and a share of the \
draws (at most {max_rule_share:.0%} for a new one, {max_rules_total:.0%} for all together; the rest, at least \
{min_uniform:.0%}, stays uniform over theorems). Use them to change how often an origin or a kind of theorem is \
drawn (a focus rule cannot).

HOW RULES ARE CHECKED. After the next round trains, a script measures each rule's prediction on held-back decisions \
(the confirm half of the diagnosis set), against a control slice: the prediction's compare_sql (by default the same \
move kind outside the prediction's slice), which should be decisions the rule does not target but that the rest of \
training affects alike. The effect is (this line's change over the round on the slice minus its change on the \
control) minus (the same difference for the uniform lines over the same round), paired by decision; 95% interval \
from a bootstrap over theorem groups plus the spread between the three uniform seeds. So what this line's training \
does to every slice alike (the mined negatives above all) does not count for or against a rule. A rule is \
effective when its improvement reaches {eff_rank} in rank, nll or kind_nll ({eff_top} in top1/top10) with the \
interval above 0; harmful when the interval is below 0 (dropped); unclear otherwise (kept {shrink_after} rounds, \
then made weaker: mult halfway to 1, share halved). A rule that only frees draws (mult < 1) predicts how much its \
slice may lose (at_least <= 0); it is harmful only if the slice clearly loses more. OVERSHOOT: a focus rule with \
adjust = false and a move kind is made one step weaker whenever, over the goals where its moves are candidates, the \
model now gives that kind more probability on average than the kind's share of the decisions (by more than \
{overshoot:.0%} with the interval above 0; the reverse for mult < 1). The script also compares the whole score with \
the uniform lines every round: if this line falls behind them (its score worse than every uniform seed's and than \
their mean by {overall_harm} or more, or its change clearly worse by that much), every rule is made weaker. When a \
kept rule's side effects cost more than it gains, stage B's revise_rule can weaken or drop it, with the measurement \
as the reason.

CALIBRATION. The first message has a table per origin group: each move kind's share of the decisions and the mean \
probability the model gives it. For a well-trained model the two are equal; the score pays heavily for decisions \
where the right kind gets almost no probability (the last column: INST and SPLIT decisions where CITE gets more \
than half the mass).

LESSONS FROM EARLIER LINES (not this line):
- v4b_opus_s0 (same start, all 8 rounds, overlap negatives): its selection score beat the uniform lines every round \
(round 8: 1.569 against 1.70-1.83), top1 by only 0.8 points (59.6% against 58.4-59.0%). Almost all of the gain was \
the choice of move kind on INST decisions (MEET INST kind_nll 0.73 against 1.12), from adjust = false rules that \
drew INST moves on older formulas (k_from_end >= 3) 2 to 8 times as often. In-kind nll (which witness, which lemma) \
hardly moved, in any line, except NAMED CITE (7.95 against 9.09). The score stopped improving after round 4 \
(1.567, then 1.57-1.62); 34 of its 40 rule checks were unclear.
- Why those rules worked (doc 1125): with overlap negatives, the training loss almost never saw the lemmas the \
model scored highest at INST goals (their overlap rank was typically in the thousands), so the model learnt to give \
CITE far more probability than evaluation, which scores every lemma, can afford. At evaluation every model of every \
line over-predicts CITE (mean p_cite 0.13-0.32 per origin group, where 6-16% of decisions are CITEs), and 12-13% of \
MEET INST decisions have p_cite > 0.5. The adjust = false INST rules pushed back against that by hand. This line's \
mined negatives attack the cause, so the same rules may now overshoot. In round 0 do not add adjust = false rules \
against the CITE over-prediction: round 1 shows what the mined negatives do; then use the calibration table.
- v4_opus_s0 (first attempt, stopped after round 1): CITE x3 (logit-adjusted) clearly improved its own slices \
(rank against uniform +0.36 on helper CITE, +1.24 on NAMED CITE) but moved probability from INST and SPLIT to CITE in \
every origin (learning which lemma to cite raised lemma scores at INST and SPLIT goals, a leak), and SPLIT x0.3 lost \
0.22 nll on SPLIT. With mined negatives the loss now sees exactly the lemmas that leak, so the leak should be much \
smaller, but weigh every gain inside a kind against the choice between kinds."""

STAGE_A = COMMON + A4.STAGE_A[len(A4.COMMON):]
STAGE_B = COMMON + A4.STAGE_B[len(A4.COMMON):].replace(
    "prediction: slice_sql over diag's static columns (submit_focus may leave it empty: then it is the rule's own \
condition), a metric",
    "prediction: slice_sql over diag's static columns (submit_focus may leave it empty: then it is the rule's own \
condition), compare_sql (the control slice; empty: the same move kind outside the slice), a metric")
assert STAGE_B != COMMON + A4.STAGE_B[len(A4.COMMON):], "the stage-B prompt changed: update the replacement"
_SMOKE = "Each accepted rule is smoke-tested with the plan so far"
assert _SMOKE in STAGE_B, "the stage-B prompt changed: update the replacement"
STAGE_B = STAGE_B.replace(_SMOKE, "Each accepted theorem rule is smoke-tested with the plan so far (focus rules are not)")

PREDICTION = {"type": "object", "properties": {
    "slice_sql": {"type": "string", "description": "SQL condition over diag's static columns; empty: the rule's own "
                  "condition (focus rules only)"},
    "compare_sql": {"type": "string", "description": "SQL condition for the control slice (decisions outside the "
                    "slice that the rule does not target); empty: the same move kind outside the slice"},
    "metric": {"type": "string", "enum": ["rank", "nll", "top1", "top10", "kind_nll"]},
    "at_least": {"type": "number", "description": "forecast improvement over the control and the uniform lines "
                 "(positive = better), or <= 0: the largest loss accepted on the slice"}},
              "required": ["slice_sql", "metric", "at_least"]}


def _with_prediction(t: dict) -> dict:
    t = {**t, "input_schema": {**t["input_schema"], "properties": {**t["input_schema"]["properties"],
                                                                     "prediction": PREDICTION}}}
    t.pop("strict", None)
    return t


SUBMIT_FOCUS = _with_prediction(A4.SUBMIT_FOCUS)
SUBMIT_RULE = _with_prediction(next(t for t in A4.TOOLS_B if t["name"] == "submit_rule"))
TOOLS_A = A4.TOOLS_A
TOOLS_B = [SUBMIT_FOCUS if t["name"] == "submit_focus" else SUBMIT_RULE if t["name"] == "submit_rule" else t
           for t in A4.TOOLS_B]


def fmt(template: str, th, **kw) -> str:
    return A4.fmt(template, th, overshoot=th.overshoot_margin, **kw)
