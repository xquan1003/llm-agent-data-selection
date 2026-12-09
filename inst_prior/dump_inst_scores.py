"""Hao's loop/evaluate.py, plus what it takes to tune the INST prior (inst_prior.py) offline (11/29).

Runs evaluate.py's main unchanged (same --ckpt / --sample / --out, its per-decision table is written as usual) and
also writes, next to --out:

  <out>.inst_dec.parquet    one row per decision: part, row, kind, target logit, the target's prior features
                            (t_newest, t_match, t_best; INST only), lse_inst / lse_split / lse_cite (log-sum-exp of
                            the logits per kind), lse_inst0 (the INST candidates with no prior feature), and top0:
                            the 64 largest logits among those, descending
  <out>.inst_cands.parquet  one row per INST candidate with some prior feature: part, row, feat (bits newest=1,
                            match=2, best=4), logit, is_target

With a bonus w·feat added to the featured candidates, every decision's rank, rank_in_kind (up to 64 + featured)
and nll can be recomputed without the GPU (tune_inst_prior.py).

Run where evaluate.py runs, from the repository root with loop/ on the path:

  export PYTHONUTF8=1 PYTHONPATH="loop/nowmi;loop"
  python ../inst_prior/dump_inst_scores.py --ckpt runs/v5_opus_s0/round8/train/model.pt \
      --sample data/samples/select.parquet --out runs/v5_opus_s0/round8/eval/select_prior.parquet \
      --lemmas-of-sample --cuda-cache-gb 1
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.cwd()))
import evaluate as E  # noqa: E402  (loop)
from inst_prior import FramePrior  # noqa: E402

BUDGET, TOP0 = 20000, 64
_state: dict = {}
DEC: dict[str, list] = {k: [] for k in ("part", "row", "kind", "t_logit", "t_newest", "t_match", "t_best", "lse_inst",
                                         "lse_split", "lse_cite", "lse_inst0", "top0")}
CAND: dict[str, list] = {k: [] for k in ("part", "row", "feat", "logit", "is_target")}
_static, _score = E.static_batch, E.score_batch


def static_batch(part, b, rows, extra):
    if _state.get("part") is not part:
        _state.update(part=part, prior=FramePrior(part.graph, budget=BUDGET, dedup=False))
    _state["b"] = b
    return _static(part, b, rows, extra)


def lse(x: np.ndarray) -> float:
    return float(np.logaddexp.reduce(x)) if len(x) else float("-inf")


@torch.no_grad()
def score_batch(model, b, dev, scores=None):
    logits = (model(b) if scores is None else scores).float()
    out = _score(model, b, dev, logits)
    assert _state["b"] is b
    part, prior = _state["part"], _state["prior"]
    lg = logits.cpu().numpy().astype(np.float64)
    n, ni, ns = b.size, len(b.inst_dec), len(b.split_dec)
    inst, split, cite = lg[:ni], lg[ni:ni + ns], lg[ni + ns:]
    i0 = np.concatenate([[0], np.cumsum(np.bincount(b.inst_dec, minlength=n))])
    s0 = np.concatenate([[0], np.cumsum(np.bincount(b.split_dec, minlength=n))])
    per = len(b.cite_dec) // n
    for d in range(n):
        r = int(b.rows[d])
        sl = slice(i0[d], i0[d + 1])
        ik, iv = b.inst_k[sl].astype(np.int64), b.inst_v[sl].astype(np.int64)
        f = prior.features(part.goal(r).astype(np.int64), ik, iv)
        code = f[:, 0].astype(np.int64) | (f[:, 1].astype(np.int64) << 1) | (f[:, 2].astype(np.int64) << 2)
        li = inst[sl]
        tgt = int(b.target[d])
        ti = tgt - i0[d] if i0[d] <= tgt < i0[d + 1] else -1
        z = code == 0
        DEC["part"].append(part.name); DEC["row"].append(r); DEC["kind"].append(int(b.kind[d]))
        DEC["t_logit"].append(float(lg[tgt]))
        tf = f[ti] if ti >= 0 else np.zeros(3, np.uint8)
        DEC["t_newest"].append(bool(tf[0])); DEC["t_match"].append(bool(tf[1])); DEC["t_best"].append(bool(tf[2]))
        DEC["lse_inst"].append(lse(li)); DEC["lse_split"].append(lse(split[s0[d]:s0[d + 1]]))
        DEC["lse_cite"].append(lse(cite[d * per:(d + 1) * per]))
        l0 = li[z]
        if ti >= 0 and z[ti]:  # the target is counted apart: drop it from the featureless pool
            l0 = np.delete(li, ti)[np.delete(z, ti)]
        DEC["lse_inst0"].append(lse(l0))
        DEC["top0"].append(np.sort(l0)[::-1][:TOP0].tolist())  # float64: exact ties with t_logit
        keep = np.flatnonzero(~z)
        CAND["part"] += [part.name] * len(keep); CAND["row"] += [r] * len(keep)
        CAND["feat"] += code[keep].tolist(); CAND["logit"] += li[keep].tolist()
        CAND["is_target"] += (keep == ti).tolist()
    return out


E.static_batch, E.score_batch = static_batch, score_batch

if __name__ == "__main__":
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    E.main()
    pq.write_table(pa.table(DEC), out.with_suffix(".inst_dec.parquet"), compression="zstd")
    pq.write_table(pa.table(CAND), out.with_suffix(".inst_cands.parquet"), compression="zstd")
    print(f"wrote {out.with_suffix('.inst_dec.parquet')} ({len(DEC['row'])} decisions) and "
          f"{out.with_suffix('.inst_cands.parquet')} ({len(CAND['row'])} featured INST candidates); "
          f"prior stats of the last part {dict(_state['prior'].stats) if 'prior' in _state else {}}", flush=True)
