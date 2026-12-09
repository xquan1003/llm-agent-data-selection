"""The agent loop and its three prompts.

run_agent() is a plain loop over the Anthropic Messages API: send the conversation, run the tools the model
asks for, send the results back, until the stage's `finish` tool is called or the call budget is used up.
Every model turn is written to a transcript file as it happens: the model's (summarised) thinking, what it
said, each tool call with its input and result, the stop reason and the token usage. If the API fails, the
transcript keeps everything up to the failure and run_agent returns the error instead of raising.
ScriptedClient stands in for the API in dry runs: it replays a fixed list of tool calls, so the plumbing and
the checks can be tested without a key or a cost.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

MODEL = "claude-haiku-5-5"  # the first run's; --model (or --model-a/-b/-c) picks Sonnet 5.5 or Opus 5.5

# USD per million tokens: input, output, cache write (5 min), cache read. Haiku 5.5's rate for prompts of at
# most 100K tokens (ours stay far below). Used only to report an estimate; the Console bill is authoritative.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
    "claude-sonnet-5-5": (2.0, 10.0, 2.50, 0.10),
    "claude-opus-5-5": (4.0, 20.0, 5.0, 0.20),
}

COMMON = """You are part of an automated training loop for a small neural network (3.2M parameters) that guides \
proof search in first-order logic over set theory. The network sees a goal (a list of formulas, of which one must \
be shown) and scores every legal move:
- INST(k, v): formula k is "exists x. ..."; put variable v for x.
- SPLIT(k): formula k is "A and B"; prove the two sides separately.
- CITE(l): bring in lemma l from the library of the current theory file (often thousands of lemmas).
Training shows it decisions taken from human proofs (a goal and the move the human proof made there) and can \
only afford to see about 1% of the 60 million available decisions. Your job is to help decide WHICH decisions \
it sees. You cannot change the model, the code or the hyperparameters. You only use the tools you are given. \
Scripts check everything you submit on data you cannot see, and they, not you, compute every number that is kept.
Theorems have an `origin`: NAMED is a theorem a person wrote in Isabelle/ZF; the others (MEET, BETA, SUBST, CLASS, \
ARGS, EX, UNIQ, FUNC, BOX, DEF_*) are helper lemmas the translation to first-order logic generated. The final test \
counts NAMED theorems, so weaknesses on NAMED theorems matter most. Every theorem lives in a `part` (an Isabelle \
theory file such as 'ZF.Ordinal') of a `session` (ZF, ZF-Induct, ZF-ex, ZF-AC, ZF-Resid, ZF-Coind, ZF-IMP, IFOL, FOL)."""

DIAG_GLOSSARY = """Static columns of `diag` (known without the model; usable in conditions):
- part, session, origin: see above. part_depth: the part's place in the dependency order (0 depends on nothing, up to 69).
- kind: the human move's kind, 'INST', 'SPLIT' or 'CITE'.
- step: index of the decision in its proof (0 is the first); step_frac: step / trainable decisions of the proof.
- claim_decisions, claim_tree_depth: size and depth of the whole proof the decision comes from.
- style ('by', 'apply', 'isar', 'other') and stmt_len (statement length): NAMED theorems only, null otherwise.
- n_inst, n_split, n_cite: legal moves of each kind in this goal (n_cite is every lemma of the part); n_cand: their sum.
- goal_width: formulas in the goal; nv: variables in use; n_exists: EXISTS formulas in the goal.
- children: subgoals the human move left open (0: it closed its branch).
- changes_goal: false when the human move left the goal and its history exactly as they were (a no-op move).
- k_from_end: INST/SPLIT only: how many formulas were added after the one the move acts on (0 = the newest); -1 for CITE.
- v_is_fresh: INST only: the witness is a new variable.
- inst_closes, inst_closes_w: INST only: literals of the instance that close against the goal (plain and weighted count).
- inst_feat_rank: INST only: how many INST candidates beat the human one on inst_closes_w (a symbolic baseline); -1 otherwise.
- lemma_synthetic: CITE only: the lemma is a schema instance the translation generated. lemma_is_def: it is a definition.
- lemma_cites_part: CITE only: how often training-pool proofs of this part cite the lemma; lemma_cites_all: the same \
summed over all parts by lemma name (schema instances count in their own part only). Null for other kinds.
- cite_overlap: CITE only: literal overlap of the lemma with the goal; cite_overlap_rank: lemmas of the part with a \
larger overlap (a symbolic baseline). Null / -1 for other kinds.
Model columns (from the current model; NOT usable in conditions): rank (candidates scored above the human move; 0 is \
best), nll (-ln of the probability given to the human move), rank_in_kind (rank among candidates of the same kind), \
p_inst, p_split, p_cite (probability mass per move kind), top_kind (kind of the model's first choice), top1 (rank = 0), \
top10 (rank < 10), prev_rank and prev_rank_in_kind (the same ranks under the previous round's model; null in round 0). \
The metric `rank` is the mean of ln(1 + rank_in_kind): lower is better, a difference of -0.69 halves the rank, and \
unlike top1 it moves even where top1 is near 0. The metric `kind_nll` is -ln of the probability the model gives the \
human move's kind as a whole (p_inst, p_split or p_cite): how well it picks between INST, SPLIT and CITE, apart from \
which move of that kind it picks. top1, top10 and nll rank the human move against the moves of every kind; rank and \
rank_in_kind only against moves of its own kind, so they cannot see a model that picks the wrong kind of move.
Other columns you may look at but not use in conditions: claim (theorem name), row, lemma (lemma name), half, claim_usable.
Table `lemma`: part, lemma (id), name, synthetic, is_def, cites_part, cites_all."""

POOL_GLOSSARY = """Columns of `pool` (one row per theorem of the training pool; usable in weight_sql):
- part, session, origin, part_depth: as in diag.
- decisions: decisions in the proof; usable: trainable decisions (INST + SPLIT + CITE; CUT is never trained); \
n_inst, n_split, n_cite, n_cut: decisions of each kind in the proof. NOTE: in `pool` these count the proof's own \
moves, while in `diag` n_inst and n_cite count the legal candidates of one goal.
- part_lemmas: lemmas in the theorem's part, i.e. how many CITE candidates its goals have (diag's n_cite there).
- tree_depth: depth of the proof tree; root_width: formulas in the first goal; max_width: in the widest goal.
- lemmas_cited: distinct lemmas the proof cites; synthetic_cites: CITE moves of schema instances; min_lemma_freq: of the \
lemmas the proof cites, the smallest number of times proofs of the part cite it (null when it cites nothing).
- style, n_methods, prf_lines, assumes, iff, eq, quant, stmt_len: from the Isabelle source, NAMED theorems only (null otherwise).
- group_kind: 'named', 'private' (a helper used by one named theorem), 'shared' (by several), 'def', 'orphan'; \
n_users: named theorems whose proofs use the helper.
- times_sampled: decisions training has drawn from this theorem so far.
Use coalesce() for the null columns. Table `lemma` as in stage A. Table `weakness`: name, where_sql, metric."""

STAGE_A = COMMON + """

STAGE A: DIAGNOSE. The current model has just been scored on the diagnosis set: for each sampled decision, the \
model ranked every legal move of the goal, and a script recorded where the human proof's move landed. Table `diag` \
has one row per decision of the discover half (the other half is held back for checking you).
{glossary}

Find kinds of decisions on which the model is clearly worse than on comparable decisions, described ONLY by static \
columns, so that the same description can later select training data. Work like an analyst:
1. Start from move kind and origin, then cut further (candidate counts, goal width, position in the proof, how \
often the cited lemma occurs in training, whether the move changes the goal, ...).
2. Compare like with like: a CITE among 60,000 lemmas is harder than one among 500; control for that.
3. Look at a few concrete decisions with show_examples before you believe a pattern.
4. Submit with submit_weakness. A script re-tests it on the confirm half and accepts it only if there the slice has \
at least {min_dec} decisions from at least {min_groups} theorem groups (so aim for about as many on the discover \
half), and is worse than the comparison (by default: the other decisions of the same move kinds) by at least \
{min_gap} in top1/top10/kind_nll, {min_gap_nll} in nll or {min_gap_rank} in rank, with a 95% interval (bootstrap over theorem \
groups) that excludes 0. A refusal is information: do not resubmit small variations of a refused condition.
5. Use the history. prev_rank shows where the model moved since the last round, and slice_history gives a slice's \
numbers under every earlier model. The first message lists the rules already in the plan for the next round (the \
base plan, kept by a script from earlier rounds' checks): a weakness such a rule already targets needs no new rule \
unless its check shows that it is not working. Look for what the plan does not yet cover.
6. The first message also has the script's kind check: per origin and move kind, how top1 among all moves and \
kind_nll changed since the previous round's model (and since the round-0 model). A harmed cell means the model now \
picks the wrong KIND of move there more often. Describe such a weakness with metric kind_nll or top1, not rank.
Budget: {max_calls} tool calls in all. Submit your first candidate by call {first_by} at the latest, then refine. \
Do not use claim names, and do not submit more than {max_weak} weaknesses. Prefer few, large, well-separated ones. \
Call finish when done, with a summary of what you found and what you ruled out; it is fine to finish with no weakness."""

# Stage B's paragraph on per-kind multipliers: refused by default, the old text when a line
# allows them (run_round --kind-weights on).
KIND_WEIGHTS_OFF = """- every decision of a drawn theorem is trained, with the loss over all its candidate moves. \
A rule cannot draw only one move kind (kind_weights are switched off in this line). Earlier lines tried CITE-only \
and INST-only draws: they raised the ranking inside that kind but taught the model to put probability on CITE in \
the SPLIT and INST decisions of the same theorems (NAMED SPLIT top1 0.98 -> 0.84 in two rounds, with the loss \
restricted to the drawn kind's candidates), and fewer decisions were right overall. A rule that favours theorems \
with many CITE decisions also trains their SPLIT and INST decisions, which keeps the choice between kinds in place. \
The accepted card shows which kinds the rule draws (draws_by_kind, named_draws_by_kind);"""
KIND_WEIGHTS_ON = """- kind_weights (optional): multipliers for a drawn theorem's decisions by move kind. Without them a drawn theorem \
contributes one of its usable decisions chosen uniformly, so a theorem whose decisions are mostly of another kind \
dilutes the rule; with INST 0, SPLIT 0, CITE 1 the rule draws only the CITE decisions of the theorems it favours. \
The accepted card shows which kinds the rule draws (draws_by_kind, named_draws_by_kind). How such draws are trained \
(since round 2 of this line): the draws a rule adds beyond a theorem's natural mix of move kinds (all the draws of a \
CITE-only rule, the excess of a favoured kind otherwise) are trained with the loss over the candidates of the \
decision's own kind only. They teach which CITE (or INST, or SPLIT) to choose, but not that this kind of move is more \
often right. That choice between kinds is learned only from draws that keep a theorem's natural mix: uniform \
sampling, rules without kind_weights (or the kind-neutral part of kind_weights; the card's full_loss_share) and the \
script's repair draws. This was added after round 1, where CITE-only and INST-only draws from NAMED theorems taught \
the model to put far more probability on CITE in NAMED goals (NAMED INST kind_nll +1.9, NAMED SPLIT top1 -0.06), \
while the ranking inside each kind improved. So: to improve the ranking inside a move kind, use kind_weights; to \
improve the choice between kinds (a harmed cell of the kind check), use a rule without kind_weights and predict it \
with top1 or kind_nll;"""

STAGE_B = COMMON + """

STAGE B: RULES. You are given weakness cards (confirmed on held-back data), the base plan (rules a script has \
already kept for the next round, from earlier rounds' checks) and the ledger of earlier rounds.
{glossary}

For each weakness that the base plan does not already cover and that you think more of some training data could \
fix, write a sampling rule:
- hypothesis: why the model is weak there, and why more of the favoured decisions should help;
- weight_sql: an SQL expression over the columns of `pool` giving each theorem a non-negative weight. Training \
draws theorems in proportion to it. Example: `case when origin = 'NAMED' and n_cite > 0 then 4.0 else 1.0 end`;
{kind_weights_text}
- prediction: what a script will measure on the diagnosis set (confirm half) after the next round: slice_sql over \
diag's static columns (the decisions the rule should improve), a metric (rank, top1, top10 or kind_nll) and \
at_least. With rank or kind_nll, at_least is how much more the slice's value will fall than that of its comparison \
decisions (the other decisions of the slice's move kinds), as a positive number; with top1 or top10 it is the value \
the slice will reach. Prefer rank when the slice's top1 is near 0: a few hundred decisions cannot show a change of \
top1 from 0. Optionally a guard: another slice, a metric and max_drop (the largest worsening you accept, in that \
metric: a rise for rank and kind_nll, a fall for top1 and top10). The weakness card gives the slice's current values \
(confirm and confirm_rank). A prediction that cannot fail is useless; one you do not believe is dishonest. The check \
judges the rule in the metric of its prediction and calls it effective only if its slice improves, relative to its \
comparison, by at least {effect_min} in rank, {effect_min_top} in top1/top10 or {effect_min_kind} in kind_nll, with \
the interval on the better side of 0; a forecast below that forecasts that the rule will not be confirmed;
- confidence: your probability, from 0 to 1, that after the next round the script's check judges the rule \
effective. Base it on evidence (what slice_history shows earlier rounds' draws did to this kind of decision, how \
directly the rule reaches the decisions, the pilots), not on how much you like the idea. A rule you give at least \
{conf_min} is protected from noise: when its first check is unclear it keeps its full share for one more round, and \
you cannot withdraw it this round unless a measurement shows harm (to change your mind, resubmit it with a lower \
confidence and say why). Nothing protects a rule judged harmful. Your record is kept and shown to you: for every \
rule, the confidence you gave and what its first check said. If at least {calib_n} of your high-confidence rules \
have been checked and fewer than {calib_rate:.0%} of them were effective, the protection stops. Honest, calibrated \
numbers are what earn it.
The script accepts a rule only if at least {min_claims} pool theorems get draws, no theorem gets more than \
{max_share:.0%} of the rule's draws, and the rule is not uniform sampling. It then trains {smoke_steps} steps with \
the rule to check memory and speed, and refuses a rule that needs more than {vram:.0f} GB of GPU memory or runs more \
than {slowdown}x slower than the last round (rules that favour very large proofs do).
At most {max_new} new rules per round, and their prediction slices may not overlap by more than {max_overlap:.0%} on \
the diagnosis set, so that the check can tell which rule did what. Do not resubmit a rule of the base plan.
Rules may use only pool attributes: the diagnosis theorems are not in the pool. The weakness is on decisions, \
the rule is on theorems: check with query_pool how many pool theorems your rule favours and that they do contain \
the kind of decision you want.
There is no pilot gate: an accepted rule goes into the next round with at most {max_new_share:.0%} of the draws, and \
that round's training is its test. After it, a script compares on the confirm half how your prediction's metric \
on its slice changed against its comparison decisions (95% interval over theorem groups) and decides whether the \
rule stays: an effective rule is confirmed and kept in later rounds, an unclear one gets another round (two with high \
confidence) and then a smaller share, a harmful one is dropped. The script also runs the kind check after every \
round: per origin and move kind, top1 among all moves and kind_nll. When a cell gets clearly worse (top1 down by at \
least {kind_top1}, or kind_nll up by at least {kind_nll}, interval excluding 0), every rule whose full-loss draws \
reach that origin is judged harmful_guard and its share halved. While a cell is still clearly worse than under the \
round-0 model, the script takes a share of {repair:.2f} of all draws out of the uniform share and gives it to uniform sampling inside that origin's theorems \
(natural mix of move kinds), until the check is clean. Before you conclude that \
choosing data cannot fix a weakness, look the slice up with slice_history: an earlier round's plan may already have \
moved it; and compare it with the table of what each training run drew (in the first message), to see whether \
more draws of a kind of decision moved its slice before.{pilot_text}
You have {max_calls} tool calls. Call finish with a summary of your hypotheses."""

PILOT_TEXT = """
run_pilot (optional) trains a copy of the current model for {pilot_steps} steps with 70% of draws from one rule and \
30% uniform, and the same steps uniformly from the same start, and reports how the rule's slice moved under the \
rule against uniform (paired, mean ln(1 + rank_in_kind), 95% interval, on a few hundred discover-half decisions). \
Use it only to justify a larger share: a rule whose pilot shows a clear gain (at most -{effect_min} with the interval \
below 0) may get up to {max_piloted:.0%}. A pilot takes about {pilot_minutes} minutes of the GPU; you have {max_pilots}. \
A pilot without a clear gain is no reason to drop a rule: pilots are short and see few decisions."""

STAGE_C = COMMON + """

STAGE C: ALLOCATE. The script has already placed the rules of the base plan with their shares; those are fixed. \
Share out the rest between this round's new rules and uniform sampling: each new rule gets at most \
{max_new_share:.0%} (up to {max_piloted:.0%} if its pilot showed a clear gain), all new rules together at most \
{max_new_total:.0%}, all rules (base plan included) at most {max_rules:.0%}, and at least {min_uniform:.0%} stays \
uniform so that what the model already knows is not forgotten. The uniform share, the base plan's shares and the new \
rules' shares sum to 1. A share for a rule you are unsure of costs little: the next round's check decides whether it \
stays. Call submit_allocation once, with the reason for each share."""


def api_key(name: str) -> str | None:
    """The key from the environment, or on Windows from the user's saved environment (setx), which a process
    started before the key was set does not see. The value is never printed or stored."""
    v = os.environ.get(name)
    if v or os.name != "nt":
        return v
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            return winreg.QueryValueEx(k, name)[0]
    except OSError:
        return None


def _usage_of(response) -> dict:
    u = getattr(response, "usage", None)
    if u is None:
        return {}
    return {k: int(getattr(u, k, 0) or 0) for k in
            ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}


def cost_usd(model: str, usage: dict) -> float | None:
    p = PRICES.get(model)
    if not p:
        return None
    return round((usage.get("input_tokens", 0) * p[0] + usage.get("output_tokens", 0) * p[1]
                  + usage.get("cache_creation_input_tokens", 0) * p[2]
                  + usage.get("cache_read_input_tokens", 0) * p[3]) / 1e6, 4)


def _jsonable(x):
    try:
        json.dumps(x)
        return x
    except TypeError:
        return str(x)


def run_agent(client, system: str, first_message: str, tools: list[dict], execute: Callable[[str, dict], str],
              transcript: Path, max_calls: int = 25, model: str = MODEL, max_tokens: int = 20000,
              done: Callable[[], bool] = lambda: False, nudge: Callable[[int], str | None] = lambda calls: None,
              api_options: dict | None = None) -> dict:
    """Runs one stage. `execute(name, input)` runs a tool and returns its result as text; `done()` says the
    stage has ended (its finish or submit tool was accepted); `nudge(calls)` may return a note that is added to
    the next tool results. Returns {"log", "usage", "turns", "error"}; never raises on an API error."""
    messages = [{"role": "user", "content": first_message}]
    log: list[dict] = []
    usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0,
             "cache_read_input_tokens": 0}
    calls, turn, error = 0, 0, None
    t_start = time.time()

    def save() -> None:
        transcript.write_text(json.dumps(
            {"model": model, "api_options": api_options or {}, "system": system, "tools": [t["name"] for t in tools],
             "first_message": first_message, "log": log, "usage": usage, "cost_usd": cost_usd(model, usage),
             "tool_calls": calls, "error": error, "seconds": round(time.time() - t_start, 1)},
            indent=1, ensure_ascii=False), encoding="utf-8")

    while calls < max_calls and not done():
        turn += 1
        t = time.time()
        try:
            response = client.messages.create(model=model, max_tokens=max_tokens, system=system, tools=tools,
                                              messages=messages, **(api_options or {}))
        except Exception as e:  # keep what was done so far; the caller decides what to do without this stage
            error = f"{type(e).__name__}: {str(e)[:800]}"
            log.append({"turn": turn, "error": error})
            break
        u = _usage_of(response)
        usage["requests"] += 1
        for k, v in u.items():
            usage[k] += v
        messages.append({"role": "assistant", "content": response.content})
        thinking = "\n".join((getattr(b, "thinking", "") or "") for b in response.content if b.type == "thinking").strip()
        text = " ".join(b.text for b in response.content if b.type == "text").strip()
        log.append({"turn": turn, "stop_reason": response.stop_reason, "usage": u, "seconds": round(time.time() - t, 1),
                    **({"thinking": thinking} if thinking else {}), **({"say": text} if text else {})})
        uses = [b for b in response.content if b.type == "tool_use"]
        if response.stop_reason == "pause_turn":
            save()
            continue
        if response.stop_reason == "max_tokens":
            error = "the model's reply hit max_tokens"
            break
        if not uses:  # the model stopped without a tool call: remind it how a stage ends
            calls += 1
            if response.stop_reason == "end_turn" and calls < max_calls:
                messages.append({"role": "user", "content": "Use a tool, or end the stage with its finish tool."})
                save()
                continue
            break
        results = []
        for b in uses:
            calls += 1
            inp = dict(b.input)
            try:
                out = execute(b.name, inp) if calls <= max_calls else "ERROR: no tool calls left"
            except Exception as e:  # a failure of our script, not of the agent: report it and go on
                out = f"ERROR: the tool failed ({type(e).__name__}: {str(e)[:300]})"
                log.append({"turn": turn, "script_error": f"{b.name}: {type(e).__name__}: {str(e)[:800]}"})
            log.append({"turn": turn, "call": calls, "tool": b.name, "input": _jsonable(inp), "result": out})
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": out})
        note = nudge(calls) if not done() else None
        if calls >= max_calls - 2 and not done():
            note = (note + " " if note else "") + f"{max(0, max_calls - calls)} tool calls left."
        if note:
            results.append({"type": "text", "text": note})
            log.append({"turn": turn, "note_to_model": note})
        messages.append({"role": "user", "content": results})
        save()
    save()
    return {"log": log, "usage": usage, "turns": turn, "tool_calls": calls, "error": error,
            "cost_usd": cost_usd(model, usage)}


class ScriptedClient:
    """Stands in for anthropic.Anthropic() in dry runs: each call to messages.create returns the next scripted
    step, a list of (tool name, input) pairs. It tests the loop, the tools and the checks, not any judgment."""

    def __init__(self, steps: list[list[tuple[str, dict]]]):
        self._steps = list(steps)
        self._n = 0
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **_):
        if not self._steps:
            return SimpleNamespace(content=[SimpleNamespace(type="text", text="(script ended)")],
                                   stop_reason="end_turn")
        blocks = []
        for name, inp in self._steps.pop(0):
            self._n += 1
            blocks.append(SimpleNamespace(type="tool_use", id=f"scripted_{self._n}", name=name, input=inp))
        return SimpleNamespace(content=blocks, stop_reason="tool_use")


def make_client(kind: str):
    if kind == "anthropic":
        import anthropic
        key = api_key("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        return anthropic.Anthropic(api_key=key, max_retries=4, timeout=600)
    if kind == "gemini":
        from gemini_client import GeminiClient
        return GeminiClient(api_key=api_key("GEMINI_API_KEY"))
    raise ValueError(kind)


def api_options(kind: str, effort: str = "high") -> dict:
    """Request options per provider: Claude gets adaptive thinking with a summary we can keep, an effort level
    and automatic prompt caching (each turn re-sends the conversation, so its prefix is read from the cache)."""
    if kind == "anthropic":
        return {"thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": effort},
                "cache_control": {"type": "ephemeral"}}
    return {}
