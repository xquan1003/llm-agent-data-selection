# loop: the agent training loop

Run everything from the repository root, which serves as the working folder. Besides `loop/` it expects:

| Path | Contents |
|---|---|
| `ai-fol/` | a checkout of ai-fol with `patches/aifol-1116.patch` and `loop/patch_aifol.py` applied (not included) |
| `isa_traces/` | the decision traces of the corpus (not included) |
| `data/split.tsv.gz`, `data/claims_tags.csv.gz` | the grouped split and claim tags (included) |
| `data/tables/`, `data/samples/` | lemma and claim tables, and the fixed diagnosis and selection samples, built by `build_tables.py` |
| `data/uniform_ref/` | per-round evaluations of the three uniform lines, used by the v4/v5 checks |
| `runs/` | one folder per line: each round's training, evaluation, agent transcripts, and the ledger |

Training needs `AIFOL_SPLIT=data/split.tsv.gz` and `AIFOL_SPLIT_COLUMN=agent_split`; `common.py` sets both.
The API key is read only from the environment and is never written to any file, log or ledger.

## Scripts

| File | Purpose |
|---|---|
| `patch_aifol.py` | Applies our changes to `ai-fol/` (idempotent): weighted sampling (`--weights`), a learning-rate schedule that spans rounds (`--schedule-steps/--schedule-offset`), logging the decisions drawn at each step, per-decision weighting, same-kind loss, cross-platform checkpoint loading, and it installs `aifol_focus.py` and `aifol_mine.py` as training modules. |
| `build_tables.py` | One pass over the traces: lemma table and the two fixed samples. |
| `build_pool_decisions.py` | Up to 6 decisions per training theorem (about 580k rows), used to estimate a plan's sampling mix and to let the agent write per-decision conditions. |
| `evaluate.py` | Scores every decision of a sample with one checkpoint, one row per decision. |
| `eval_parallel.py` | Runs several `evaluate.py` processes on shares of a sample, under a memory guard, and merges them into the same table a single process would write. |
| `run_line.py` | One line: rounds 0 to 8, one call of the round script per round; the last round only trains, scores and checks. Stops on a failed round, an API error, a cost above `--max-usd`, or a selection-set top-1 drop beyond `--max-drop-all` / `--max-drop-named`. Re-running resumes. |
| `run_round.py`, `agent_core.py`, `agent_tools.py` | Theorem-Rule agent (v3): one round is train → evaluate → check every rule of the previous plan and carry it over → agent stages → write the plan, weights and ledger. Rules give shares to theorems. |
| `run_round_v4.py`, `agent_v4.py`, `v4.py`, `aifol_focus.py` | Decision-Rule agent (v4b): rules may also multiply the sampling weight of decisions that match a condition (origin, move kind, goal width, lemma citation count, ...). Checks compare the rule's slice against the same slice of the three uniform lines in the same round, with a theorem-group bootstrap. |
| `run_round_v5.py`, `agent_v5.py`, `v5.py`, `aifol_mine.py` | Hard-Negative agent (v5): training draws 24 of the 32 hard CITE negatives by the current model's score (`--mined-negatives 24`); rule checks subtract a control slice; an overshoot check shrinks uncorrected rules that push their move kind past its true share; the agent sees a calibration table. |
| `report_round.py` | Writes a readable report of one round: agent steps, verdicts, the carried-over plan, the decision mix actually drawn, metrics, forecast checks, cost. |
| `sim_cite_negatives.py` | The diagnosis behind the hard negatives: compares the CITE partition function seen in training with the one at evaluation (overlap negatives vs. model-mined negatives). GPU. |
| `analyze_static.py` | How much of the rank differences static features explain; one depth-3 decision tree per move kind. |
| `db.py`, `common.py` | DuckDB access and shared paths and settings. |
| `test_db.py`, `test_v4.py`, `test_v5.py`, `test_mine.py` | Unit tests on real data (`python -m pytest loop/test_v4.py -q` etc.); `test_mine.py` needs a GPU. |
| `dry_run_*.json`, `gemini_client.py`, `nowmi/` | A scripted fake LLM for dry runs (`--llm scripted`), an unused Gemini client, and a Windows workaround that `common.py` puts on the subprocess path. |

## Rules and checks (all versions)

- Each round the agent may add only a few new rules (`max_new_rules`, `max_new_focus` in the thresholds). The uniform part is at least 40% (30% for v3), and in v4/v5 each move kind keeps a floor on its sampling share (INST 30%, SPLIT 25%, CITE 5%).
- Every new rule comes with a forecast (slice, metric, expected change, confidence); new rules are smoke-tested for memory and speed before training.
- After the next round trains, the script, not the agent, checks each rule on the held-back half of the diagnosis split: effective, unclear, or harmful. Effective rules are kept, unclear ones shrink and are dropped if they stay unclear, harmful ones are dropped. The agent cannot change these carried-over rules.
- All rounds continue one 18,000-step cosine schedule (peak 3e-4, 500 warm-up steps, decay to 10%); round 0 reuses a checkpoint only if its saved schedule matches.

## Running a line

```bash
python loop/patch_aifol.py
python loop/build_tables.py
python loop/build_pool_decisions.py
export ANTHROPIC_API_KEY=...
python loop/run_line.py --run runs/v5_repro --m0 runs/w_uniform_s0/round0/model.pt --model claude-opus-5-5 \
    --runner run_round_v5.py --last 8 --max-usd 15
python loop/report_round.py --run runs/v5_repro --round 0
```

Use `--runner run_round_v4.py` for the Decision-Rule agent and the default `run_round.py` for the Theorem-Rule agent.
