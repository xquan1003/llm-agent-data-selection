"""Model-mined hard negatives for the CITE candidates of training batches (marker "mine patch", 2026-11-25).

loop/patch_aifol.py copies this file to ai-fol/python/aifol/train/mine.py; supervised.py's --mined-negatives K uses it.

Why. A training decision's loss sees 64 of a part's lemmas as CITE candidates: the right one (or a random stand-in),
the 32 with the largest literal overlap with the goal, and 31 random ones, each standing for about 1/31 of the rest
(--sampled-softmax). Parts have 38k-93k lemmas. On the diagnosis set the lemmas the trained model
scores highest at INST goals are almost never among the 32 by overlap (1.4% of the confidently wrong INST decisions;
median overlap rank 3,383) and are drawn at random with probability ~31/60,000 per step. So the loss estimates the
CITE block's log-partition 3.4 nats too low on CITE decisions and 5.3 too low on INST decisions (8.3 on INST
decisions where evaluation gives CITE more than half the mass), and the model learns to put far more probability on
CITE than evaluation, which scores every lemma, can afford: at evaluation every model of every line over-predicts
CITE (mean p_cite 0.13-0.32 where 6-16% of decisions are CITEs) and INST kind_nll is the largest part of the score.

What. Every part visit, the lemma statements are embedded once with the current model (no gradient). Every step, the
batch's goals are read with the current model (no gradient) and every lemma is scored against them; the K highest
(the right lemma left out) become hard negatives that stand for themselves. build_batch fills the remaining hard
slots by overlap and draws the random ones from the lemmas not already taken, so no lemma is counted twice. With
K = 24 of 32, the loss's estimate of the CITE log-partition is off by about 0.1 nats instead of 3-8. The lemma embeddings are at most one visit old.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from aifol.data.traces import MoveKind
from aifol.model.graph import compile_plan, subgraph


class Miner:
    def __init__(self, k: int, table_chunk: int = 4096, budget: int = 1 << 25):
        self.k = int(k)
        self.table_chunk = table_chunk  # lemma statements per plan when embedding the table
        self.budget = budget  # elements of one [batch, lemmas, width] attention block in cite_scores
        self._part = None
        self._table: torch.Tensor | None = None
        self.mine_s = 0.0
        self.table_s = 0.0
        self.tables = 0

    def reset(self) -> None:
        """Forget the lemma table (call before the part is released)."""
        self._part = self._table = None

    def stats(self) -> dict:
        """Seconds spent since the last call (mining per step, embedding tables) and tables embedded; resets them."""
        out = {"mine_s": round(self.mine_s, 2), "mine_table_s": round(self.table_s, 2), "mine_tables": self.tables}
        self.mine_s = self.table_s = 0.0
        self.tables = 0
        return out

    @staticmethod
    def _embed(model, part, roots: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
        sub, old = subgraph(part.graph, roots)
        plan = compile_plan(sub, num_fixed=model.encoder.num_fixed)
        h = model.encoder(plan, primitives=model.primitive_rows([part.pred_names[p] for p in plan.primitives]))
        return h, plan.node_positions(np.searchsorted(old, roots))

    @torch.no_grad()
    def table(self, model, part) -> torch.Tensor:
        """[lemmas, dim]: the part's lemma statements embedded by the current model, once per part."""
        if self._part is not part or self._table is None:
            self._table = None
            t = time.perf_counter()
            st = part.lemma_statement
            out = torch.empty(len(st), model.dim, device=model.fresh.device)
            for s in range(0, len(st), self.table_chunk):
                h, pos = self._embed(model, part, st[s:s + self.table_chunk])
                out[s:s + self.table_chunk] = h[model._long(pos)]
                del h
            self._part, self._table = part, out
            self.table_s += time.perf_counter() - t
            self.tables += 1
        return self._table

    @torch.no_grad()
    def mine(self, model, part, rows: np.ndarray, goals: list[np.ndarray], overlap: np.ndarray) -> list[np.ndarray]:
        """Per decision of the batch: the K lemmas the model scores highest for its goal, the right lemma of a CITE
        decision left out. overlap: part.overlap(goals), [lemmas, batch]."""
        e = self.table(model, part)
        t = time.perf_counter()
        n = len(part.lemma_statement)
        k = min(self.k, n - 1)
        if k <= 0:
            return [np.zeros(0, dtype=np.int64) for _ in rows]
        h, pos = self._embed(model, part, np.concatenate(goals))
        gp = np.full((len(goals), max(len(g) for g in goals)), -1, dtype=np.int64)
        at = 0
        for d, g in enumerate(goals):
            gp[d, :len(g)] = pos[at:at + len(g)]
            at += len(g)
        gp = model._long(gp)
        c, pad = model.in_context(h[gp.clamp(min=0)], gp < 0)
        del h
        b, w = gp.shape
        # lemmas per cite_scores block: its [batch, chunk, width] attention within budget, and at most 4096 so that
        # the [batch, chunk, 2 * dim] head input and its hidden layer stay a few hundred MB (GPU memory counts against
        # system commit on Windows)
        chunk = int(max(256, min(4096, self.budget // max(1, b * w))))
        ov = torch.as_tensor(np.ascontiguousarray(overlap.T), device=e.device)  # [batch, lemmas]
        scores = model.cite_scores(c, pad, e, ov, chunk)  # [batch, lemmas]
        moves = np.asarray(part.move[rows])
        for d in np.flatnonzero(moves == MoveKind.CITE):
            scores[d, int(part.lemma[rows[d]])] = float("-inf")
        top = scores.topk(k, dim=1).indices.cpu().numpy().astype(np.int64)
        self.mine_s += time.perf_counter() - t
        return [top[d] for d in range(len(rows))]
