"""Tests of the trainer's mine patch: model-mined hard CITE negatives. One small part of the traces; the
last test needs the GPU and M0.

    python -m pytest loop/test_mine.py -q
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

import common  # noqa: F401  (sets up the ai-fol path)
from common import TRACES

PART = "ZF-Induct.ListN"
M0 = common.RUNS / "m0_teammate_v03_s0" / "model.pt"


@pytest.fixture(scope="module")
def part():
    from aifol.data.examples import Part
    return Part(TRACES / PART, max_width=1024, cache=common.CACHE)


def test_complement_never_draws_excluded_and_is_uniform():
    from aifol.data.examples import _complement
    rng = np.random.default_rng(0)
    excl = np.array([0, 3, 4, 9, 9, 17])
    x = _complement(rng, 20, excl, 200_000)
    assert not np.isin(x, excl).any() and x.min() >= 0 and x.max() < 20
    counts = np.bincount(x, minlength=20)[np.setdiff1d(np.arange(20), excl)]
    assert counts.min() > 0.95 * counts.mean() and counts.max() < 1.05 * counts.mean()


def test_sampled_estimate_of_the_partition_is_unbiased():
    """The mined path's estimate: exact terms for the target and the hard lemmas, n_rand draws from the rest each
    standing for (rest / n_rand) lemmas. Its expectation is the full sum."""
    from aifol.data.examples import _complement
    rng = np.random.default_rng(1)
    n = 5000
    z = rng.standard_normal(n) * 2
    top = np.argsort(-z)[:24]
    excl = np.concatenate([top, [7]])
    rest = n - len(np.unique(excl))
    ests = []
    for _ in range(4000):
        r = _complement(rng, n, excl, 39)
        ests.append(np.exp(z[7]) + np.exp(z[top]).sum() + rest / 39 * np.exp(z[r]).sum())
    assert abs(np.mean(ests) / np.exp(z).sum() - 1) < 0.01


def test_mined_batch_structure(part):
    from aifol.data.examples import build_batch
    from aifol.data.traces import MoveKind
    rng = np.random.default_rng(2)
    rows = part.sample(rng, 32, "train")
    n = len(part.lemma_statement)
    assert n > 200
    goals = [part.goal(r) for r in rows]
    ov = part.overlap(goals)
    mined = [rng.choice(n, 24, replace=False) for _ in rows]
    for d, r in enumerate(rows):  # put the right lemma among the mined ones: it must be left out of them
        if part.move[r] == MoveKind.CITE:
            mined[d][0] = int(part.lemma[r])
    b = build_batch(part, rows, rng, num_fixed=1024, mined=mined, overlap=ov)
    per = len(b.cite_dec) // len(rows)
    assert per == 64 and len(b.cite_dec) == per * len(rows)
    lem = b.cite_lemma.reshape(len(rows), per)
    lw = b.log_weight[len(b.inst_dec) + len(b.split_dec):].reshape(len(rows), per)
    for d, r in enumerate(rows):
        is_cite = part.move[r] == MoveKind.CITE
        m = mined[d][mined[d] != (int(part.lemma[r]) if is_cite else -1)]
        top = lem[d, 1:33]
        assert len(set(top)) == 32
        assert set(m) <= set(top)  # every mined lemma is a hard one
        rand = lem[d, 33:]
        assert not np.isin(rand, top).any()
        if is_cite:
            assert lem[d, 0] == part.lemma[r] and not (lem[d, 1:] == part.lemma[r]).any()
            assert lw[d, 0] == 0
            ex = 33
            nr = 31
        else:
            assert not np.isin(lem[d, 0], top)
            assert lw[d, 0] > 0
            ex = 32
            nr = 32
        assert (lw[d, 1:33] == 0).all()
        assert np.allclose(lw[d, 33:], np.log((n - ex) / nr))
        # the overlap-picked hard ones are the largest overlaps outside the mined ones
        rest = top[~np.isin(top, m)]
        others = np.setdiff1d(np.arange(n), np.concatenate([top, [lem[d, 0]] if is_cite else []]))
        if len(rest):
            assert ov[rest, d].min() >= ov[others, d].max() - 1e-6
    # the target index of a CITE decision points at slot 0 of its block
    at = len(b.inst_dec) + len(b.split_dec)
    for d, r in enumerate(rows):
        if part.move[r] == MoveKind.CITE:
            assert b.target[d] == at + d * per


def test_without_mined_sampling_is_unchanged(part):
    from aifol.data.examples import build_batch
    rows = part.sample(np.random.default_rng(3), 16, "train")
    a = build_batch(part, rows, np.random.default_rng(4), num_fixed=1024)
    b = build_batch(part, rows, np.random.default_rng(4), num_fixed=1024, mined=None, overlap=None)
    assert np.array_equal(a.cite_lemma, b.cite_lemma) and np.array_equal(a.log_weight, b.log_weight)


@pytest.mark.skipif(not torch.cuda.is_available() or not M0.exists(), reason="needs the GPU and M0")
def test_miner_picks_the_lemmas_evaluation_scores_highest(part):
    import evaluate as E
    from aifol.data.examples import build_batch
    from aifol.data.traces import MoveKind
    from aifol.model.policy import Policy
    from aifol.train.mine import Miner
    model = Policy.load(str(M0), "cuda:0")
    rows = part.sample(np.random.default_rng(5), 8, "train")
    goals = [part.goal(r) for r in rows]
    ov = part.overlap(goals)
    miner = Miner(24)
    mined = miner.mine(model, part, rows, goals, ov)
    lemmas = E.lemma_table(model, part)
    with E.batch_without_plan():
        b = build_batch(part, rows, np.random.default_rng(0), num_fixed=model.encoder.num_fixed, all_lemmas=True,
                        max_inst=1 << 30)
    n = len(part.lemma_statement)
    zc = E.logits(model, part, b, lemmas).float().cpu().numpy()[len(b.inst_dec) + len(b.split_dec):].reshape(len(rows), n)
    for d, r in enumerate(rows):
        z = zc[d].copy()
        if part.move[r] == MoveKind.CITE:
            assert int(part.lemma[r]) not in set(mined[d])
            z[int(part.lemma[r])] = -np.inf
        kth = np.sort(z)[-24]
        assert len(mined[d]) == 24 and z[mined[d]].min() >= kth - 1e-3
    s = miner.stats()
    assert s["mine_tables"] == 1 and s["mine_s"] > 0
