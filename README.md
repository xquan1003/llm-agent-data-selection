# Letting an LLM Agent Choose the Training Data for a Logic Prover

Code and results for our CS 224V (Stanford, Fall 2026) final project.
Xinhao Quan and Hao Zhang; mentor: Jiuding Sun. Paper: [`paper.pdf`](paper.pdf).

A small policy network guides proof search in the `ai-fol` first-order prover on Isabelle/ZF claims. It is trained by
imitation on 59M human proof steps, and one 18,000-step run sees about 1% of them, normally drawn uniformly. We put an
LLM agent (Claude Opus 5.5) into the training loop: every 2,000 steps it reads the policy's errors, names a weak slice
of decisions, and rewrites the sampling rules with a forecast. Scripts re-test every claim it makes on data it cannot
see, against three uniform runs with the same start and schedule. Each model is judged by how many of 2,539 held-out
claims it proves by search (1,000 expansions per claim).

| Model | Claims proved (of 2,539) |
|---|---|
| Agent's sampling rules (Theorem-Rule / Decision-Rule) | 94 / 95 |
| Uniform sampling, 3 seeds | 108 / 108 / 126 |
| Hard-Negative agent (model-mined CITE negatives) | **140** |
| Hard-Negative + INST recency prior during search | **184** |

## Reproduce the paper's tables (no GPU, standard library only)

```bash
python3 scripts/demo_results.py              # Tables 3 and 5: proved claims per origin, exact McNemar tests
python3 scripts/demo_agent_round.py          # what the agent did in one round (Hard-Negative line, round 0)
python3 scripts/demo_agent_round.py v4b_opus_s0 4    # any line (v3_opus_s0, v4b_opus_s0, v5_opus_s0), round 0-8
```

`demo_results.py` reads the per-claim search logs in `test_eval/search*/`; a claim counts as proved only if the proof
was found and accepted by the checker.

## Layout

| Path | Contents |
|---|---|
| `paper.pdf` | The paper. |
| `scripts/` | The two read-only demos above. |
| `loop/` | The agent loop: `run_line.py` runs a line of 8 rounds; `run_round.py` (Theorem-Rule), `run_round_v4.py` (Decision-Rule) and `run_round_v5.py` (Hard-Negative) run one round (train, evaluate, check the previous rules, agent stages, write the next plan); `agent_*.py` hold the prompts and tools; `agent_tools.py`, `v4.py`, `v5.py` the script checks; `aifol_focus.py` the decision-level rules; `aifol_mine.py` the model-mined negatives; `patch_aifol.py` applies these to `ai-fol`; `test_*.py` unit tests. See [`loop/README.md`](loop/README.md). |
| `runs/` | The three agent lines of the paper, `v3_opus_s0` (Theorem-Rule), `v4b_opus_s0` (Decision-Rule), `v5_opus_s0` (Hard-Negative): `ledger.json` (every plan, check and cost) and per round the agent transcripts (`stage_a.json`, `stage_b.json`), rules (`cards.json`) and focus rules (`focus.json`). |
| `baselines/curriculum_full.py` | Training of the uniform baselines on the same round schedule (`--method uniform --seed 0/1/2`). |
| `eval/` | `build_split.py` (the grouped train/diagnosis/selection/test split) and `eval_test.py` (proof search over the test claims). |
| `data/` | The split (`split.tsv.gz`) and claim tags (`claims_tags.csv.gz`). |
| `test_eval/` | Held-out evaluation: the test sample (`test.parquet`), step scoring (`score_test.py`, `compare_steps.py`, `scores/`; `table2.py` prints the paper's Table 2 from `scores/`, needs duckdb), proof search (`search.sh`, `compare_search.py`), and per-claim search results: `search/` for the Hard-Negative model with and without the INST prior, `search_baselines/` for all other models. |
| `inst_prior/` | The INST recency prior (`inst_prior.py`), its tuning on the selection split (`tune_inst_prior.py`, `dump_inst_scores.py`, `inst_prior_check.py`), the analysis behind it (`inst_anatomy.py`), and the patch that adds it to search (`inst_prior_search.patch`). |
| `patches/aifol-1116.patch` | Our patch to `ai-fol`: split-aware held-out claims and weighted sampling. |

## Full reproduction (GPU and `ai-fol` needed)

`ai-fol` is our mentor's prover and is not public, so it is not included; training, step scoring and proof search all
need it. Model checkpoints and the translated corpus are several GB and are available from the authors on request.

We trained on one RTX 5090 (32 GB) under WSL2; one agent line of 8 rounds takes 13-21 hours and $6-10 in API calls.
The commands below are the ones we ran, adapted to this layout; they need `ai-fol`, the corpus and the checkpoints,
and we have not re-run them end to end in this layout. Give `ai-fol` and other inputs as absolute paths: several
scripts start their child processes inside the `ai-fol` checkout.

```bash
pip install -r requirements.txt               # Python 3.12
# 1. ai-fol: apply patches/aifol-1116.patch, then (from the repository root, with ai-fol checked out as ./ai-fol)
python loop/patch_aifol.py                    # our training-side changes (idempotent)
# 2. uniform baselines, three seeds
python baselines/curriculum_full.py --aifol $PWD/ai-fol --traces $TRACES --split $PWD/data/split.tsv.gz \
    --tags $PWD/data/claims_tags.csv.gz --method uniform --seed 0 --run $PWD/runs/w_uniform_s0
# 3. an agent line from the common start (round 0 of the uniform run), e.g. the Hard-Negative line
export ANTHROPIC_API_KEY=...                  # your own key; read from the environment only
python loop/run_line.py --run runs/v5_repro --m0 runs/w_uniform_s0/round0/model.pt --model claude-opus-5-5 \
    --runner run_round_v5.py --last 8 --max-usd 15
# 4. test set: step scores and proof search (budget 1,000 expansions)
PYTHONPATH=loop python test_eval/score_test.py v5=$PWD/runs/v5_repro/round8/train/model.pt
AIFOL=$PWD/ai-fol bash test_eval/search.sh v5 $PWD/runs/v5_repro/round8/train/model.pt
# INST prior: apply inst_prior/inst_prior_search.patch to ai-fol, copy inst_prior/inst_prior.py to
# ai-fol/python/aifol/search/inst_prior.py, and search under a new name with
# AIFOL=$PWD/ai-fol bash test_eval/search.sh v5_prior $PWD/runs/v5_repro/round8/train/model.pt --search-args='--prior 2,1,2 --prior-dedup'
```

The agent-line checks compare against per-round evaluations of the uniform lines (`data/uniform_ref/`), and the unit
tests in `loop/` expect the start checkpoint at `runs/m0_teammate_v03_s0/model.pt`; see `loop/README.md`.

## Use of AI tools

Claude Opus 5.5 is the agent under study. We also used an AI coding assistant to help write and debug code and
analyze results; all numbers in the paper were checked against the logs in this repository.
