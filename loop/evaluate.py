"""Scores a fixed sample of decisions with a checkpoint: one row per decision ("teacher forced": the model
ranks every legal move of the goal the human proof was in; it does not search).

    python loop/evaluate.py --ckpt runs/X/model.pt --sample data/samples/diag.parquet --out runs/X/eval/diag.parquet

Columns that do not depend on the model (computed from the trace):
  part, claim, row, step, claim_usable, step_frac, origin, half, grp, kind,
  n_inst, n_split, n_cite     legal moves of each kind (CITE: every lemma of the part)
  goal_width, nv, n_exists    formulas in the goal, variables in use, EXISTS formulas in the goal
  children                    subgoals the move left open (0: it closed its branch)
  changes_goal                false when the move left the goal and its history as they were
  k_from_end                  INST/SPLIT: how many formulas were added after the one the move acts on
  v_is_fresh                  INST: the witness is the fresh variable
  inst_closes, inst_closes_w  INST: body literals of the instance that close against the goal (and weighted)
  inst_feat_rank              INST: candidates of the decision with a larger weighted count (a symbolic baseline)
  lemma, lemma_synthetic, lemma_is_def, lemma_cites_part, lemma_cites_all   CITE: the lemma and how often the
                              training pool cites it
  cite_overlap, cite_overlap_rank   CITE: its literal overlap with the goal and lemmas with a larger one
Columns from the model:
  rank       candidates the model scores above the human move (0: first)
  nll        -ln of the probability it gives the human move
  rank_in_kind   the same among candidates of the human move's kind only
  p_inst, p_split, p_cite    probability mass per move kind
  top_kind   the kind of the model's first candidate
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import torch

import common
import db
from common import CACHE, MOVE_NAME, TABLES, TRACES
import aifol.data.examples as examples
import aifol.data.traces as traces
from aifol.data.examples import Part, build_batch
from aifol.model.graph import EXISTS, compile_plan, subgraph
from aifol.model.policy import Policy, decision_of

# Memory. Traces are compressed Arrow files, and Trace.open decompresses every column of a part's
# decisions: in a large part goal, history and history_value are 2.5-2.7 GB each. evaluate.py needs goal and
# history only on the scored rows (and the row after each), so read_decisions decompresses one record batch at a
# time, keeps those rows, and hands Part a decisions table without the rest. Arrow's allocator (mimalloc) keeps
# what it frees, so release() gives it back after every part.
PART_COLUMNS = ("claim", "move", "k", "v", "lemma", "nv")  # what Part reads from decisions, besides goal


def release() -> None:
    gc.collect()
    pa.default_memory_pool().release_unused()


def read_decisions(name: str, need: np.ndarray) -> tuple[pa.Table, np.ndarray, dict[int, np.ndarray]]:
    """A part's decisions for Part, the children of every row, and the history of each row in `need`.
    The table has the columns Part reads, whole, except goal: rows not in `need` get an empty goal. So Part's
    goal(r) is exact for r in need, and what Part derives from every row's width (rows, too_wide) is not: main
    deletes those. history and history_value are never decompressed whole."""
    with pa.memory_map(str(TRACES / name / "decisions.arrow")) as f:
        schema = ipc.open_file(f).schema
        cols = lambda names: ipc.IpcReadOptions(included_fields=[schema.names.index(c) for c in names])
        small = ipc.open_file(f, options=cols([*PART_COLUMNS, "children"])).read_all()
        big = ipc.open_file(f, options=cols(["goal", "history"]))
        need = np.unique(need[(need >= 0) & (need < small.num_rows)])
        goals: dict[int, np.ndarray] = {}
        history: dict[int, np.ndarray] = {}
        start = 0
        for i in range(big.num_record_batches):
            batch = big.get_batch(i)
            stop = start + batch.num_rows
            here = need[(need >= start) & (need < stop)]
            if len(here):
                for col, out in (("goal", goals), ("history", history)):
                    a = batch.column(col)
                    off, val = a.offsets.to_numpy(), a.values.to_numpy()
                    for r in here:
                        out[int(r)] = val[off[r - start]:off[r - start + 1]].copy()
            del batch
            start = stop
        del big
    assert start == small.num_rows, (name, start, small.num_rows)
    width = np.zeros(small.num_rows, dtype=np.int64)
    width[need] = [len(goals[int(r)]) for r in need]
    offsets = np.concatenate([[0], np.cumsum(width)]).astype(np.int32)
    values = np.concatenate([goals[int(r)] for r in need]) if len(need) else np.zeros(0, np.uint32)
    gtype = schema.field("goal").type
    goal = pa.ListArray.from_arrays(pa.array(offsets, pa.int32()), pa.array(values, gtype.value_type), type=gtype)
    table = pa.table({**{c: small[c] for c in PART_COLUMNS}, "goal": goal}).replace_schema_metadata(schema.metadata)
    return table, small["children"].to_numpy(), history


@contextlib.contextmanager
def decisions_from(table: pa.Table):
    """While Part loads: Trace.open takes `table` for decisions.arrow instead of reading the file."""
    read = traces._read
    traces._read = lambda path: table if Path(path).name == "decisions.arrow" else read(path)
    try:
        yield
    finally:
        traces._read = read


# Lemmas once per part. With all_lemmas, build_batch puts the goals and every lemma statement of
# the part into one plan for model(b): on a part with 90k lemmas that plan is ~90% of the batch's CPU time, and
# embedding it ~7 GB of GPU memory (which on Windows counts against system commit), for every batch. A formula's
# embedding depends only on what it reaches, so logits() embeds the lemmas once per part (lemma_table) and each
# batch's goals alone, and build_batch skips its plan (batch_without_plan). The scores are model(b)'s.

def embed(model: Policy, part: Part, roots: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    """The encoder's output for what `roots` reach, definitions followed as in build_batch, and each root's
    position in it."""
    sub, old = subgraph(part.graph, roots)
    plan = compile_plan(sub, num_fixed=model.encoder.num_fixed)
    h = model.encoder(plan, primitives=model.primitive_rows([part.pred_names[p] for p in plan.primitives]))
    return h, plan.node_positions(np.searchsorted(old, roots))


@torch.no_grad()
def lemma_table(model: Policy, part: Part, chunk: int = 8192) -> torch.Tensor:
    """[lemmas, dim]: every lemma statement's embedding. Each chunk is one plan; smaller chunks need less GPU memory
    but compile the definitions they reach again (ZF-Coind.Dynamic, 91k lemmas: chunk 2048 32 s and 0.9 GB,
    8192 12 s and 2.2 GB, all at once 5 s and 5.5 GB)."""
    st = part.lemma_statement
    out = torch.empty(len(st), model.dim, device=model.fresh.device)
    for s in range(0, len(st), chunk):
        h, pos = embed(model, part, st[s:s + chunk])
        out[s:s + chunk] = h[model._long(pos)]
    return out


@torch.no_grad()
def logits(model: Policy, part: Part, b, lemmas: torch.Tensor) -> torch.Tensor:
    """model(b) for a batch of build_batch(all_lemmas=True), with the lemma embeddings given."""
    goals = [part.goal(r) for r in b.rows]
    h, pos = embed(model, part, np.concatenate(goals))
    gp = np.full((len(goals), max(len(g) for g in goals)), -1, dtype=np.int64)
    at = 0
    for d, g in enumerate(goals):
        gp[d, :len(g)] = pos[at:at + len(g)]
        at += len(g)
    gp = model._long(gp)
    c, pad = model.in_context(h[gp.clamp(min=0)], gp < 0)
    # Witnesses in chunks: witnesses() copies the goal's context once per witness ([witnesses, width, dim]), 6.5 GB at
    # once for 3,336 witnesses of goals ~1,000 wide (ZF.IntDiv.3); each witness's vector is its own.
    wc = 256
    wvec = torch.cat([model.witnesses(c, pad, b.nv, b.wit_dec[s:s + wc], b.wit_v[s:s + wc])
                      for s in range(0, len(b.wit_v), wc)]) if len(b.wit_v) else \
        model.witnesses(c, pad, b.nv, b.wit_dec, b.wit_v)
    inst = model.inst_scores(c, wvec, b.inst_dec, b.inst_k, b.inst_w, b.inst_feat, 1 << 17)  # forward()'s chunks
    split = model.split_scores(c, b.split_dec, b.split_k)
    per = len(b.cite_dec) // len(goals)
    assert per == len(lemmas) and np.array_equal(b.cite_lemma[:per], np.arange(per))  # every lemma, in order
    overlap = torch.as_tensor(b.cite_feat, device=lemmas.device).view(len(goals), per)
    cite = model.cite_scores(c, pad, lemmas, overlap, 4096).reshape(-1)
    return torch.cat([inst, split, cite])


class _NoPlan:
    primitives = ()

    @staticmethod
    def node_positions(idx) -> np.ndarray:
        return np.full(len(idx), -1, dtype=np.int64)


@contextlib.contextmanager
def batch_without_plan():
    """While build_batch runs: no plan (goal_pos and cite_pos come out -1, primitive_names empty); logits() embeds."""
    sg, cp = examples.subgraph, examples.compile_plan
    examples.subgraph = lambda g, roots, definitions=True: (None, np.zeros(0, dtype=np.int64))
    examples.compile_plan = lambda sub, num_fixed=None: _NoPlan()
    try:
        yield
    finally:
        examples.subgraph, examples.compile_plan = sg, cp


@torch.no_grad()
def score_batch(model: Policy, b, dev, scores: torch.Tensor | None = None) -> dict[str, np.ndarray]:
    """scores: the batch's logits when the caller has them (logits()); else model(b)."""
    logits = (model(b) if scores is None else scores).float()
    n = b.size
    dec = decision_of(b, dev)
    n_inst, n_split = len(b.inst_dec), len(b.split_dec)
    kind = torch.cat([torch.zeros(n_inst), torch.ones(n_split), torch.full((len(b.cite_dec),), 2.0)]).long().to(dev)
    tgt = torch.as_tensor(b.target, dtype=torch.long, device=dev)
    idx = dec * 3 + kind
    mk = torch.full((n * 3,), float("-inf"), device=dev).scatter_reduce(0, idx, logits, "amax")
    zk = torch.zeros(n * 3, device=dev).scatter_add(0, idx, (logits - mk[idx]).exp())
    lse = torch.where(zk > 0, mk + zk.clamp(min=1e-30).log(), torch.full_like(mk, float("-inf"))).view(n, 3)
    log_z = torch.logsumexp(lse, dim=1)
    t_logit = logits[tgt]
    above = logits > t_logit[dec]
    rank = torch.zeros(n, dtype=torch.long, device=dev).scatter_add(0, dec, above.long())
    same = above & (kind == kind[tgt][dec])
    rank_in = torch.zeros(n, dtype=torch.long, device=dev).scatter_add(0, dec, same.long())
    p = (lse - log_z[:, None]).exp()
    return {"rank": rank.cpu().numpy(), "nll": (log_z - t_logit).cpu().numpy(),
            "rank_in_kind": rank_in.cpu().numpy(), "p_inst": p[:, 0].cpu().numpy(),
            "p_split": p[:, 1].cpu().numpy(), "p_cite": p[:, 2].cpu().numpy(),
            "top_kind": mk.view(n, 3).argmax(1).cpu().numpy()}


def static_batch(part: Part, b, rows: np.ndarray, extra: dict) -> dict[str, np.ndarray]:
    n = b.size
    n_inst = np.bincount(b.inst_dec, minlength=n)
    n_split = np.bincount(b.split_dec, minlength=n)
    per = len(b.cite_dec) // n
    out = {"n_inst": n_inst, "n_split": n_split, "n_cite": np.full(n, per)}
    kind = part.move[rows]
    width = np.array([part.goal_offsets[r + 1] - part.goal_offsets[r] for r in rows])
    out["goal_width"], out["nv"] = width, part.nv[rows].astype(np.int64)
    out["n_exists"] = np.array([(part.graph.kind[part.goal(r)] == EXISTS).sum() for r in rows])
    k, v = part.k[rows].astype(np.int64), part.v[rows].astype(np.int64)
    acts = (kind == 1) | (kind == 4)
    out["k_from_end"] = np.where(acts, width - 1 - k, -1)
    out["v_is_fresh"] = np.where(kind == 1, v == out["nv"], False)
    # INST: the symbolic features of the human move and where they rank it.
    closes, closes_w, feat_rank = np.zeros(n), np.zeros(n), np.full(n, -1)
    inst_start = np.concatenate([[0], np.cumsum(n_inst)])
    for d in np.flatnonzero(kind == 1):
        f = b.inst_feat[inst_start[d]:inst_start[d + 1]]
        t = b.target[d] - inst_start[d]
        closes[d], closes_w[d] = f[t]
        feat_rank[d] = int((f[:, 1] > f[t, 1]).sum())
    out["inst_closes"], out["inst_closes_w"], out["inst_feat_rank"] = closes, closes_w, feat_rank
    # CITE: the lemma, how often training cites it, and where the literal overlap ranks it.
    lem = np.where(kind == 2, part.lemma[rows].astype(np.int64), -1)
    ov = b.cite_feat.reshape(n, per)
    out["lemma_id"] = lem
    out["cite_overlap"] = np.array([ov[d, lem[d]] if lem[d] >= 0 else np.nan for d in range(n)])
    out["cite_overlap_rank"] = np.array([int((ov[d] > ov[d, lem[d]]).sum()) if lem[d] >= 0 else -1 for d in range(n)])
    # Whether the move changed anything: a single child with the same goal and history.
    children = extra["children"][rows]
    same = np.zeros(n, dtype=bool)
    hist = extra["history"]
    for d, r in enumerate(rows):
        if children[d] == 1 and r + 1 < len(part.move):
            same[d] = (np.array_equal(part.goal(r), part.goal(r + 1))
                       and np.array_equal(hist[int(r)], hist[int(r) + 1]))
    out["children"], out["changes_goal"] = children.astype(np.int64), ~same
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--where", default="", help="SQL condition on the sample's columns")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-parts", type=int, default=0)
    ap.add_argument("--lemmas-of-sample", action="store_true",
                    help="read the lemma rows of the scored parts only, not of all ~7M lemmas (about 8 GB less "
                         "memory per process; same output). eval_parallel.py sets it for every shard")
    ap.add_argument("--joint", action="store_true",
                    help="embed the lemmas with each batch's goals (model(b)), as originally: slower and much more "
                         "GPU memory; the same scores")
    ap.add_argument("--cuda-cache-gb", type=float, default=6.0,
                    help="return PyTorch's cached GPU memory once it holds more than this. On Windows the GPU memory a "
                         "process holds counts against system commit, so eval_parallel.py sets it low for every shard")
    a = ap.parse_args()
    dev = torch.device(a.device)
    model = Policy.load(a.ckpt, a.device)
    num_fixed = model.encoder.num_fixed
    con = db.connect()
    cond = f"where {a.where}" if a.where else ""
    sample = db.arrow(con, f"select * from '{a.sample}' {cond} order by part, row")
    lem_cond = f"where part in (select distinct part from '{a.sample}' {cond})" if a.lemmas_of_sample else ""
    lemmas = db.rows(con, f"select part, lemma, name, synthetic, is_def, cites_part, cites_all "
                          f"from '{TABLES / 'lemmas.parquet'}' {lem_cond}")
    lem_by_part: dict[str, dict] = {}
    for p, i, name, syn, isdef, cp, ca in lemmas:
        lem_by_part.setdefault(p, {})[i] = (name, syn, isdef, cp, ca)
    parts = sample["part"].to_pylist()
    names = sorted(set(parts))
    if a.max_parts:
        names = names[:a.max_parts]
    cols: dict[str, list] = {}
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    done = 0
    for name in names:
        sel = sample.filter(pc.equal(sample["part"], name))
        rows_all = sel["row"].to_numpy()
        t = time.perf_counter()
        dec, children, history = read_decisions(name, np.concatenate([rows_all, rows_all + 1]))
        with decisions_from(dec):
            part = Part(TRACES / name, max_width=1024, cache=CACHE)
        del dec, part.rows, part.too_wide  # from the widths of every row, which the table above does not have
        release()
        extra = {"children": children, "history": history}
        info = lem_by_part.get(name, {})
        lemmas = None if a.joint else lemma_table(model, part)
        for s in range(0, len(rows_all), a.batch):
            rows = rows_all[s:s + a.batch]
            with contextlib.nullcontext() if a.joint else batch_without_plan():
                b = build_batch(part, rows, rng, num_fixed=num_fixed, all_lemmas=True, max_inst=1 << 30)
            out = static_batch(part, b, rows, extra)
            out.update(score_batch(model, b, dev, None if a.joint else logits(model, part, b, lemmas)))
            if dev.type == "cuda" and torch.cuda.memory_reserved() > a.cuda_cache_gb * 2**30:
                torch.cuda.empty_cache()  # PyTorch keeps the largest batch's memory otherwise
            lem = out.pop("lemma_id")
            li = [info.get(int(x)) if x >= 0 else None for x in lem]
            out["lemma"] = [x[0] if x else None for x in li]
            out["lemma_synthetic"] = [x[1] if x else None for x in li]
            out["lemma_is_def"] = [x[2] if x else None for x in li]
            out["lemma_cites_part"] = [x[3] if x else None for x in li]
            out["lemma_cites_all"] = [x[4] if x else None for x in li]
            out["kind"] = [MOVE_NAME[int(x)] for x in part.move[rows]]
            out["top_kind"] = [("INST", "SPLIT", "CITE")[int(x)] for x in out["top_kind"]]
            for key, val in out.items():
                cols.setdefault(key, []).extend(val.tolist() if isinstance(val, np.ndarray) else val)
        done += len(rows_all)
        print(f"{name}: {len(rows_all)} decisions, {time.perf_counter() - t:.1f} s (total {done}, "
              f"{time.perf_counter() - t0:.0f} s)", flush=True)
        del part, children, history, extra, lemmas
        release()
    keep = pc.is_in(sample["part"], pa.array(names))
    sample = sample.filter(keep)
    table = {c: sample[c] for c in sample.column_names}
    table.update({k: pa.array(v) for k, v in cols.items()})
    table["step_frac"] = pa.array(np.array(sample["step"].to_pylist()) / np.maximum(1, np.array(sample["claim_usable"].to_pylist())))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(table), a.out, compression="zstd")
    print(f"wrote {a.out}: {len(sample)} decisions in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
