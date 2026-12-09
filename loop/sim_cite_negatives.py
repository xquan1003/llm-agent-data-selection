"""How far the training loss's estimate of the CITE block is from evaluation's.

    python loop/sim_cite_negatives.py runs/v4b_opus_s0/round8/train/model.pt ZF.Int.2,ZF.ArithSimp out.json

For every diagnosis decision of the given parts, the checkpoint scores every lemma (as evaluate.py does); then the
training-time CITE candidates are drawn 16 times each way: "overlap" (the trainer without --mined-negatives: the right
lemma or a random stand-in, 32 by literal overlap, 31 random from all others), "mined24" / "mined32" / "mined48" (that
many of the hard ones by the model's own scores, the rest by overlap, random ones from the lemmas not taken). Writes
per decision: bias_<way> = mean over draws of log(estimated CITE partition) - log(true one), and p_<way>, the CITE
probability the loss sees, next to p_cite, evaluation's. Uses the GPU; run it while nothing trains."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch, pyarrow.compute as pc
import common, db, evaluate as E
from common import TRACES, CACHE
from aifol.data.examples import Part, build_batch
from aifol.model.policy import Policy

def complement(rng, n, excl, k):
    ex = np.unique(excl)
    r = rng.integers(0, n - len(ex), k)
    return r + np.searchsorted(ex - np.arange(len(ex)), r, side="right")

ckpt, parts, out = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
model = Policy.load(ckpt, "cuda:0")
con = db.connect()
sample = db.arrow(con, f"select * from '{common.SAMPLES / "diag.parquet"}' order by part, row")
rng = np.random.default_rng(0)
recs = []
for name in parts:
    sel = sample.filter(pc.equal(sample["part"], name))
    rows_all = sel["row"].to_numpy()
    dec, children, history = E.read_decisions(name, np.concatenate([rows_all, rows_all + 1]))
    with E.decisions_from(dec):
        part = Part(TRACES / name, max_width=1024, cache=CACHE)
    del dec, part.rows, part.too_wide
    lemmas = E.lemma_table(model, part)
    n = len(part.lemma_statement)
    for s in range(0, len(rows_all), 16):
        rows = rows_all[s:s + 16]
        with E.batch_without_plan():
            b = build_batch(part, rows, rng, num_fixed=model.encoder.num_fixed, all_lemmas=True, max_inst=1 << 30)
        lg = E.logits(model, part, b, lemmas).float().cpu().numpy()
        ni, ns = len(b.inst_dec), len(b.split_dec)
        zi, zs, zc = lg[:ni], lg[ni:ni + ns], lg[ni + ns:].reshape(len(rows), n)
        ov = b.cite_feat.reshape(len(rows), n)
        for d, r in enumerate(rows):
            kind = int(part.move[r])
            li = np.logaddexp.reduce(zi[b.inst_dec == d]) if (b.inst_dec == d).any() else -np.inf
            ls = np.logaddexp.reduce(zs[b.split_dec == d]) if (b.split_dec == d).any() else -np.inf
            lc = np.logaddexp.reduce(zc[d])
            rec = {"part": name, "row": int(r), "kind": kind, "lse_cite": float(lc),
                   "p_cite": float(np.exp(lc - np.logaddexp.reduce([li, ls, lc])))}
            tgt = int(part.lemma[r]) if kind == 2 else -1
            byov = np.argsort(-ov[d])[:80]
            byz = np.argsort(-zc[d])[:80]
            for var, (m, h) in {"overlap": (0, 32), "mined24": (24, 32), "mined32": (32, 32), "mined48": (48, 48)}.items():
                ests = []
                for _ in range(16):
                    top = [x for x in byz if x != tgt][:m]
                    top += [x for x in byov if x != tgt and x not in top][:h - m]
                    top = np.array(top, dtype=np.int64)
                    excl = np.concatenate([top, [tgt]]) if tgt >= 0 else top
                    nr = 63 + 1 - len(top) - (tgt >= 0) if var != "mined48" else 31 + (tgt < 0)
                    if var == "overlap":  # the trainer's current sampling (random from everything but the target)
                        pos = tgt if tgt >= 0 else int(rng.integers(0, n))
                        t2 = [x for x in byov if x != pos][:32]
                        rand = rng.integers(0, n - 1, 31); rand = rand + (rand >= pos)
                        w = np.log(max(n - (kind == 2) - 32, 1) / (31 + (kind != 2)))
                        zz = np.concatenate([[zc[d, pos] + (0 if kind == 2 else w)], zc[d, t2], zc[d, rand] + w])
                    else:
                        rand = complement(rng, n, excl, nr)
                        w = np.log((n - len(excl)) / nr)
                        zz = np.concatenate([[zc[d, tgt]] if tgt >= 0 else [], zc[d, top], zc[d, rand] + w])
                    ests.append(np.logaddexp.reduce(zz))
                e = np.array(ests)
                rec[f"bias_{var}"] = float(e.mean() - lc)
                rec[f"p_{var}"] = float(np.exp(e - np.logaddexp(np.logaddexp(li, ls), e)).mean())
            recs.append(rec)
    print(name, len(rows_all), flush=True)
    del part, lemmas; E.release()
Path(out).write_text(json.dumps(recs))
