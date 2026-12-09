"""Decision-level sampling with a calibrated move-kind prior (marker "focus patch", 2026-11-22).

loop/patch_aifol.py copies this file to ai-fol/python/aifol/train/focus.py; supervised.py's --focus FILE reads a JSON:

    {"lemma_table": ".../data/tables/lemmas.parquet",
     "rules": [{"name": "cite_up", "mult": 3.0, "kind": "CITE", "origin": ["NAMED"],
                "goal_width": [null, 200], "k_from_end": [1, null], "lemma_cites_all": [null, 20],
                "lemma_synthetic": false}, ...]}

Every condition is optional; a rule matches a decision when all of its conditions hold. "adjust": false (default
true) leaves a rule out of the logit adjustment below: its decisions are drawn more (or less) AND the model learns
that such moves are more (or less) often right, a deliberate shift of the move-kind prior (v4b). Conditions on the state
(origin, goal_width) are the same for every candidate move of a decision; conditions on the move (kind, k_from_end
for INST/SPLIT, lemma_cites_all and lemma_synthetic for CITE) are properties of one candidate.

Sampling: inside a drawn theorem, a decision row is drawn in proportion to the product of the multipliers of the
rules its human move matches (the theorem's own share is unchanged; the weights file sets that).

Loss: the candidates of a drawn decision get log(product of the multipliers of the rules THEY would match) added to
their logits before the softmax (logit adjustment, Menon et al. 2021). If decisions whose move matches a rule are
drawn m times as often, the training distribution of moves given a goal is the natural one tilted by m on the
matching moves; adding log m to those moves' logits during training makes the model's own logits estimate the
natural distribution again. So a rule can show the model three times as many CITE decisions without teaching it
that CITE is three times as often right (the move-kind seesaw of the earlier lines).
A rule on the state only (origin, goal_width) adds the same offset to every candidate of a decision, which the
softmax ignores: it shifts which goals training sees, not what the model believes about a goal.
Evaluation never adds anything.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

INST, CITE, SPLIT = 1, 2, 4
KIND_CODE = {"INST": INST, "CITE": CITE, "SPLIT": SPLIT}
RANGE_KEYS = ("goal_width", "k_from_end", "lemma_cites_all")


class Focus:
    def __init__(self, spec: dict):
        self.rules = [r for r in spec.get("rules", []) if float(r.get("mult", 1.0)) != 1.0]
        self.lemmas: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if spec.get("lemma_table") and any(any(x is not None for x in (r.get("lemma_cites_all") or []))
                                           or r.get("lemma_synthetic") is not None for r in self.rules):
            import pyarrow.parquet as pq
            t = pq.read_table(spec["lemma_table"], columns=["part", "lemma", "synthetic", "cites_all"])
            part = np.asarray(t["part"].combine_chunks().cast("string").to_pylist(), dtype=object)
            lem = t["lemma"].to_numpy()
            syn = t["synthetic"].to_numpy(zero_copy_only=False).astype(bool)
            cit = t["cites_all"].to_numpy().astype(np.float64)
            order = np.lexsort((lem, part))
            part, lem, syn, cit = part[order], lem[order], syn[order], cit[order]
            names, start = np.unique(part, return_index=True)
            ends = list(start[1:]) + [len(part)]
            for n, s, e in zip(names, start, ends):
                size = int(lem[s:e].max()) + 1
                a, b = np.zeros(size), np.zeros(size, dtype=bool)
                a[lem[s:e]], b[lem[s:e]] = cit[s:e], syn[s:e]
                self.lemmas[str(n)] = (a, b)

    @classmethod
    def read(cls, path: str | Path) -> "Focus":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def __bool__(self) -> bool:
        return bool(self.rules)

    @staticmethod
    def _in(x: np.ndarray, rng) -> np.ndarray:
        lo, hi = (rng or [None, None]) + [None] * (2 - len(rng or []))
        ok = ~np.isnan(x)
        if lo is not None:
            ok &= x >= float(lo)
        if hi is not None:
            ok &= x <= float(hi)
        return ok

    def log_mult(self, part_name: str, origin: np.ndarray, width: np.ndarray, kind: np.ndarray, k: np.ndarray,
                 lemma: np.ndarray, offsets: bool = False) -> np.ndarray:
        """Sum over rules of log(mult) for the moves described by the arrays (one entry per move: the state's
        origin and goal width, the move's kind, its formula index k for INST/SPLIT, its lemma for CITE)."""
        n = len(kind)
        out = np.zeros(n)
        if not n or not self.rules:
            return out
        kind = np.asarray(kind)
        acts = (kind == INST) | (kind == SPLIT)
        kfe = np.where(acts, np.asarray(width, dtype=np.float64) - 1 - np.asarray(k, dtype=np.float64), np.nan)
        cites = kind == CITE
        lem_arr = self.lemmas.get(part_name)
        if lem_arr is not None:
            li = np.clip(np.asarray(lemma, dtype=np.int64), 0, len(lem_arr[0]) - 1)
            lca = np.where(cites, lem_arr[0][li], np.nan)
            lsy = np.where(cites, lem_arr[1][li].astype(np.float64), np.nan)
        else:
            lca = lsy = np.full(n, np.nan)
        feats = {"goal_width": np.asarray(width, dtype=np.float64), "k_from_end": kfe, "lemma_cites_all": lca}
        for r in self.rules:
            if offsets and r.get("adjust") is False:  # sampled, but not adjusted for
                continue
            ok = np.ones(n, dtype=bool)
            if r.get("origin"):
                ok &= np.isin(origin, list(r["origin"]))
            if r.get("kind"):
                ok &= kind == KIND_CODE[r["kind"]]
            for key in RANGE_KEYS:  # [None, None] (or no entry) is no condition
                rng = r.get(key)
                if rng and any(x is not None for x in rng):
                    ok &= self._in(feats[key], list(rng))
            if r.get("lemma_synthetic") is not None:
                ok &= lsy == float(bool(r["lemma_synthetic"]))
            out[ok] += np.log(float(r["mult"]))
        return out

    @staticmethod
    def origin_by_claim(part, origin_of_claim: dict) -> np.ndarray:
        """The origin of each of the part's claims (by claim index), from the weights file's origin column."""
        return np.array([origin_of_claim.get(n, "") for n in part.claim_names], dtype=object)

    def row_mult(self, part, rows: np.ndarray, origins: np.ndarray) -> np.ndarray:
        """Sampling multipliers of a part's decision rows (their human moves); origins: origin_by_claim()."""
        width = np.diff(part.goal_offsets)[rows]
        origin = origins[part.claim[rows]]
        lm = self.log_mult(part.name, origin, width, part.move[rows], part.k[rows], part.lemma[rows])
        return np.exp(lm)

    def candidate_offsets(self, part, batch, origins: np.ndarray) -> np.ndarray:
        """Per candidate of the batch, in the flat order of the logits (INST, SPLIT, CITE): log of the multiplier
        the candidate would have had as the human move."""
        width = np.diff(part.goal_offsets)[batch.rows]
        origin = origins[part.claim[batch.rows]]
        dec = np.concatenate([batch.inst_dec, batch.split_dec, batch.cite_dec]).astype(np.int64)
        kind = np.concatenate([np.full(len(batch.inst_dec), INST), np.full(len(batch.split_dec), SPLIT),
                               np.full(len(batch.cite_dec), CITE)])
        k = np.concatenate([batch.inst_k, batch.split_k, np.zeros(len(batch.cite_dec), dtype=np.int64)])
        lemma = np.concatenate([np.zeros(len(batch.inst_dec) + len(batch.split_dec), dtype=np.int64), batch.cite_lemma])
        return self.log_mult(part.name, origin[dec], width[dec], kind, k, lemma, offsets=True).astype(np.float32)
