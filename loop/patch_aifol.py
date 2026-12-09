"""Applies our changes to the copy of ai-fol in ../ai-fol (after patches/aifol-1116.patch). Idempotent.

1. aifol/__init__.py: the C++ core is optional (training and scoring are pure Python; Windows has no _core).
2. aifol/data/examples.py: Part.sample draws claims by Part.claim_weight when it is set (train split only);
   the split file is read as UTF-8.
3. aifol/train/supervised.py:
   --weights FILE        tsv(.gz) with columns part, claim, weight: claims are drawn in proportion to their
                         weight, and parts in proportion to the sum of their claims' weights
   --schedule-steps N    horizon of the cosine schedule (default: --steps), so that rounds are segments of one run
   --schedule-offset S   steps already done on that schedule
   --no-sample-log       do not write samples.parquet (step, part, decision row, claim, move kind)
   --save-every N        extra checkpoints
4. Memory management for the 32 GB card under Windows (marker "memory patch").
5. Per-decision weights (marker "kind patch", 2026-11-17): a weights file may also have columns m_inst, m_split,
   m_cite. Then a part's training rows are drawn directly: a claim in proportion to its weight, and inside it a
   decision in proportion to its move kind's multiplier (loop/run_round.write_weights computes them so that every
   decision gets the probability the plan's mixture gives it). Files without these columns sample as before.
6. Checkpoints from another OS (marker "path patch", 2026-11-17): a checkpoint's args hold pathlib paths of the
   OS that saved it, and Python cannot build a PosixPath on Windows (or a WindowsPath on Linux), so the teammate's
   WSL-trained round0_v03_s0.pt would not load here. aifol.model.policy.load_checkpoint retries such a load with
   those paths read as pure paths; Policy.load and supervised.py's --init use it. Weights are untouched.
7. In-kind loss (marker "kindloss patch", 2026-11-18): a weights file may also have columns f_inst, f_split,
   f_cite, the share of a decision's draws that keep the natural mix of move kinds. A decision is trained with
   f * (softmax over all its candidates) + (1 - f) * (softmax over its own kind's candidates only), so draws that
   favour one move kind teach the moves inside that kind, not how often that kind is the right one.
"""
from pathlib import Path

root = Path(__file__).resolve().parent.parent / "ai-fol" / "python" / "aifol"


def edit(path, pairs, marker="hao patch"):
    s = path.read_text(encoding="utf-8")
    if marker in s:
        print("already patched:", path.name)
        return
    for old, new in pairs:
        assert s.count(old) == 1, (path.name, old[:70], s.count(old))
        s = s.replace(old, new)
    path.write_text(s, encoding="utf-8", newline="\n")
    print("patched:", path.name)


edit(root / "__init__.py", [(
    "from aifol._core import Export, ExportKind, Kind, Library, LoadError, Rejected",
    "try:  # hao patch: the C++ core is optional\n"
    "    from aifol._core import Export, ExportKind, Kind, Library, LoadError, Rejected\n"
    "except ImportError:\n"
    "    pass")])

edit(root / "data" / "examples.py", [
    ("        c = rng.integers(0, len(first), n)\n",
     "        w = getattr(self, \"claim_weight\", None)  # hao patch: per-claim sampling weights (train only)\n"
     "        if w is not None and split == \"train\":\n"
     "            c = rng.choice(len(first), n, p=w)\n"
     "        else:\n"
     "            c = rng.integers(0, len(first), n)\n"),
    ("        with (gzip.open(path, \"rt\") if path.endswith(\".gz\") else open(path)) as f:",
     "        with (gzip.open(path, \"rt\", encoding=\"utf-8\") if path.endswith(\".gz\")\n"
     "              else open(path, encoding=\"utf-8\")) as f:"),
])

WEIGHT_FUNCS = '''def read_weights(path: Path) -> dict[str, dict[str, float]]:
    """hao patch: tsv(.gz) with columns part, claim, weight."""
    import csv, gzip
    out: dict[str, dict[str, float]] = defaultdict(dict)
    with (gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz")
          else open(path, encoding="utf-8")) as f:
        for row in csv.DictReader(f, delimiter="\\t"):
            w = float(row["weight"])
            if w > 0:
                out[row["part"]][row["claim"]] = w
    return out


def apply_weights(part: Part, w: dict[str, float]) -> None:
    """hao patch: keep the train claims with a positive weight; Part.sample draws them by weight."""
    r, _, _ = part.rows["train"]
    keep = np.array([part.claim_names[c] in w for c in part.claim[r]], dtype=bool)
    r = r[keep]
    claims, first, count = np.unique(part.claim[r], return_index=True, return_counts=True)
    part.rows["train"] = (r, first, count)
    p = np.array([w[part.claim_names[c]] for c in claims], dtype=np.float64)
    part.claim_weight = p / p.sum() if len(p) else None


def read_claims(path: Path)'''

SAMPLE_FUNC = '''def write_samples(path: Path, samples: list, claim_of: dict) -> None:
    """hao patch: every decision training drew: step, part, decision row, claim, move kind."""
    import pyarrow as pa, pyarrow.parquet as pq
    if not samples:
        return
    step = np.concatenate([np.full(len(r), s, dtype=np.int32) for s, _, r in samples])
    part = [p for _, p, r in samples for _ in range(len(r))]
    row = np.concatenate([r for _, _, r in samples])
    claim = [claim_of[p][2][int(claim_of[p][0][x])] for _, p, r in samples for x in r]
    move = np.concatenate([claim_of[p][1][r] for _, p, r in samples]).astype(np.int8)
    pq.write_table(pa.table({"step": step, "part": pa.array(part).dictionary_encode(), "row": row,
                             "claim": claim, "move": move}), path, compression="zstd")


def main() -> None:
'''

edit(root / "train" / "supervised.py", [
    ("cache: Path | None, allowed: dict | None = None):",
     "cache: Path | None, allowed: dict | None = None,\n                 claim_w: dict | None = None):"),
    ("        self._allowed = allowed  # local patch (11/15): part name -> claim names training may use\n",
     "        self._allowed = allowed  # local patch (11/15): part name -> claim names training may use\n"
     "        self._claim_w = claim_w  # hao patch: part name -> {claim name: weight}\n"),
    ("            if self._allowed is not None:\n                restrict(part, self._allowed.get(part.name, set()))\n",
     "            if self._allowed is not None:\n                restrict(part, self._allowed.get(part.name, set()))\n"
     "            if self._claim_w is not None:  # hao patch\n"
     "                apply_weights(part, self._claim_w.get(part.name, {}))\n"),
    ("def read_claims(path: Path)", WEIGHT_FUNCS),
    ("def main() -> None:\n", SAMPLE_FUNC),
    ("    ap.add_argument(\"--cache\", type=Path, default=Path(\"data/cache\"),",
     "    ap.add_argument(\"--weights\", type=Path, help=\"hao patch: tsv(.gz) of part, claim, weight\")\n"
     "    ap.add_argument(\"--schedule-steps\", type=int, default=0,\n"
     "                    help=\"hao patch: horizon of the lr schedule (0: --steps)\")\n"
     "    ap.add_argument(\"--schedule-offset\", type=int, default=0,\n"
     "                    help=\"hao patch: steps already done on the schedule\")\n"
     "    ap.add_argument(\"--no-sample-log\", action=\"store_true\", help=\"hao patch: do not write samples.parquet\")\n"
     "    ap.add_argument(\"--save-every\", type=int, default=0, help=\"hao patch: extra checkpoints every N steps\")\n"
     "    ap.add_argument(\"--cache\", type=Path, default=Path(\"data/cache\"),"),
    ("    # Evaluation parts: spread over the corpus, fixed for the run.\n",
     "    claim_w = read_weights(args.weights) if args.weights else None  # hao patch\n"
     "    all_dirs = dirs\n"
     "    if claim_w is not None:  # parts in proportion to the sum of their claims' weights\n"
     "        claims = np.array([sum(claim_w.get(d.name, {}).values()) for d in dirs], dtype=np.float64)\n"
     "        dirs = [d for d, c in zip(dirs, claims) if c > 0]\n"
     "        claims = claims[claims > 0]\n"
     "        print(f\"--weights: {sum(len(v) for v in claim_w.values())} claims in {len(dirs)} parts\", flush=True)\n"
     "    # Evaluation parts: spread over the corpus, fixed for the run.\n"),
    ("        ready = [d for d in dirs if has_lemma_kinds(d)]\n",
     "        ready = [d for d in all_dirs if has_lemma_kinds(d)]  # hao patch: the same parts whatever trains\n"),
    ("    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) * (\n"
     "        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))\n",
     "    horizon, off = args.schedule_steps or args.steps, args.schedule_offset  # hao patch\n"
     "    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + off + 1) / args.warmup) * (\n"
     "        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s + off) / horizon)))))\n"),
    ("args.max_width, args.cache, allowed)", "args.max_width, args.cache, allowed, claim_w)"),
    ("    acc: dict[str, list] = defaultdict(list)\n",
     "    acc: dict[str, list] = defaultdict(list)\n"
     "    samples: list = []  # hao patch: (step, part, decision rows)\n"
     "    claim_of: dict[str, tuple] = {}\n"),
    ("        batch = build_batch(part, rows, rng, num_fixed=args.num_fixed)\n",
     "        batch = build_batch(part, rows, rng, num_fixed=args.num_fixed)\n"
     "        if not args.no_sample_log:  # hao patch\n"
     "            if part.name not in claim_of:\n"
     "                claim_of[part.name] = (part.claim, part.move, part.claim_names)\n"
     "            samples.append((step, part.name, np.asarray(rows, dtype=np.int64)))\n"),
    ("        if step % args.eval_every == 0 or step == args.steps:\n",
     "        if args.save_every and step % args.save_every == 0 and step % args.eval_every and step != args.steps:\n"
     "            torch.save({\"model\": model.state_dict(), \"vocab\": vocab, \"args\": vars(args), \"step\": step,\n"
     "                        \"opt\": opt.state_dict()}, args.run / f\"model-{step}.pt\")  # hao patch\n"
     "            write_samples(args.run / \"samples.parquet\", samples, claim_of)\n"
     "        if step % args.eval_every == 0 or step == args.steps:\n"),
    ("            torch.save(state, args.run / f\"model-{step}.pt\")  # each evaluation's, to compare later\n",
     "            torch.save(state, args.run / f\"model-{step}.pt\")  # each evaluation's, to compare later\n"
     "            write_samples(args.run / \"samples.parquet\", samples, claim_of)  # hao patch\n"),
])

# Memory management for a 32 GB card under Windows (2026-11-16). PyTorch keeps the largest step's memory
# reserved, and Windows backs GPU memory with system commit: the first runs grew to 22 GB of VRAM and 36 GB of
# commit in 150 steps. Nothing here changes what is trained, except that a batch too large for the card is
# skipped and logged (its sample-log entry is removed).
edit(root / "train" / "supervised.py", [
    ("import argparse\n", "import argparse\nimport gc\n"),
    ("        if (step - 1) % args.visit == 0 and step > 1:\n            part, load_s = loader.next()\n",
     "        if (step - 1) % args.visit == 0 and step > 1:\n"
     "            part = None  # memory patch: free the old part before taking the next\n"
     "            gc.collect()\n"
     "            torch.cuda.empty_cache()\n"
     "            part, load_s = loader.next()\n"),
    ("        perm = torch.randperm(args.num_fixed, device=dev)\n"
     "        logits = model(batch, perm)\n"
     "        loss, rank = loss_and_ranks(logits, batch, weighted=args.sampled_softmax)\n"
     "        opt.zero_grad(set_to_none=True)\n"
     "        loss.backward()\n"
     "        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n"
     "        opt.step()\n"
     "        sched.step()\n",
     "        perm = torch.randperm(args.num_fixed, device=dev)\n"
     "        try:  # memory patch\n"
     "            logits = model(batch, perm)\n"
     "            loss, rank = loss_and_ranks(logits, batch, weighted=args.sampled_softmax)\n"
     "            opt.zero_grad(set_to_none=True)\n"
     "            loss.backward()\n"
     "            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n"
     "            opt.step()\n"
     "        except RuntimeError as e:\n"
     "            if \"out of memory\" not in str(e).lower():\n"
     "                raise\n"
     "            logits = loss = rank = None\n"
     "            opt.zero_grad(set_to_none=True)\n"
     "            gc.collect()\n"
     "            torch.cuda.empty_cache()\n"
     "            if samples and samples[-1][0] == step:\n"
     "                samples.pop()\n"
     "            acc[\"oom_skipped\"].append(step)\n"
     "            print(json.dumps({\"step\": step, \"skipped\": \"out of memory\", \"part\": part.name,\n"
     "                              \"nodes\": batch.plan.num_nodes, \"width\": int(batch.goal_pos.shape[1])}), flush=True)\n"
     "            sched.step()\n"
     "            continue\n"
     "        sched.step()\n"
     "        if torch.cuda.is_available() and torch.cuda.memory_reserved() > 10 * 2**30:\n"
     "            del logits\n"
     "            torch.cuda.empty_cache()\n"),
    ("                   \"nodes\": float(np.mean(acc[\"nodes\"])), \"part\": part.name, \"part_load_s\": round(load_s, 1)}\n",
     "                   \"nodes\": float(np.mean(acc[\"nodes\"])), \"part\": part.name, \"part_load_s\": round(load_s, 1)}\n"
     "            if torch.cuda.is_available():  # memory patch\n"
     "                rec[\"gpu_peak_gb\"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)\n"
     "                rec[\"oom_skipped\"] = len(acc[\"oom_skipped\"])\n"
     "                torch.cuda.reset_peak_memory_stats()\n"),
], marker="memory patch")

OLD_READ = '''def read_weights(path: Path) -> dict[str, dict[str, float]]:
    """hao patch: tsv(.gz) with columns part, claim, weight."""
    import csv, gzip
    out: dict[str, dict[str, float]] = defaultdict(dict)
    with (gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz")
          else open(path, encoding="utf-8")) as f:
        for row in csv.DictReader(f, delimiter="\\t"):
            w = float(row["weight"])
            if w > 0:
                out[row["part"]][row["claim"]] = w
    return out
'''
NEW_READ = '''class ClaimWeights(defaultdict):
    """kind patch: part -> {claim: weight}; .kind_mult: part -> {claim: {move: multiplier}} (1 INST, 2 CITE, 4 SPLIT)."""


def read_weights(path: Path) -> dict[str, dict[str, float]]:
    """hao patch: tsv(.gz) with columns part, claim, weight; kind patch: optional m_inst, m_split, m_cite."""
    import csv, gzip
    out = ClaimWeights(dict)
    out.kind_mult = defaultdict(dict)
    with (gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz")
          else open(path, encoding="utf-8")) as f:
        for row in csv.DictReader(f, delimiter="\\t"):
            w = float(row["weight"])
            if w > 0:
                out[row["part"]][row["claim"]] = w
                if row.get("m_inst") not in (None, ""):
                    out.kind_mult[row["part"]][row["claim"]] = {1: float(row["m_inst"]), 2: float(row["m_cite"]),
                                                                4: float(row["m_split"])}
    return out
'''
OLD_APPLY = '''def apply_weights(part: Part, w: dict[str, float]) -> None:
    """hao patch: keep the train claims with a positive weight; Part.sample draws them by weight."""
'''
NEW_APPLY = '''def apply_weights(part: Part, w: dict[str, float], mult: dict | None = None) -> None:
    """hao patch: keep the train claims with a positive weight; Part.sample draws them by weight.
    kind patch: with mult (claim -> {move: multiplier}) Part.sample draws decision rows directly: a claim by its
    weight, then inside it a decision in proportion to its move kind's multiplier."""
'''
OLD_APPLY_END = '''    part.claim_weight = p / p.sum() if len(p) else None
'''
NEW_APPLY_END = '''    part.claim_weight = p / p.sum() if len(p) else None
    part.row_weight = None  # kind patch
    if mult and len(p):
        _, inv = np.unique(part.claim[r], return_inverse=True)
        tab = np.ones((len(claims), 5))
        for i, c in enumerate(claims):
            for mv, x in (mult.get(part.claim_names[c]) or {}).items():
                tab[i, mv] = x
        m = tab[inv, part.move[r].astype(np.int64)]
        s = np.bincount(inv, weights=m, minlength=len(claims))
        rw = part.claim_weight[inv] * np.divide(m, s[inv], out=np.zeros_like(m), where=s[inv] > 0)
        part.row_weight = rw / rw.sum()
'''
edit(root / "train" / "supervised.py", [
    (OLD_READ, NEW_READ),
    ("                apply_weights(part, self._claim_w.get(part.name, {}))\n",
     "                apply_weights(part, self._claim_w.get(part.name, {}),\n"
     "                              getattr(self._claim_w, \"kind_mult\", {}).get(part.name))  # kind patch\n"),
    (OLD_APPLY, NEW_APPLY),
    (OLD_APPLY_END, NEW_APPLY_END),
], marker="kind patch")
LOAD_FUNC = '''def load_checkpoint(path):
    """path patch: torch.load; when the checkpoint was saved on another OS (its args hold pathlib paths this OS
    cannot build), the same load again with those paths read as pure paths. The weights are the same either way."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except NotImplementedError:  # pathlib.UnsupportedOperation in Python 3.13 is one
        import pathlib
        import pickle
        import types

        class AnyOS(pickle.Unpickler):
            def find_class(self, module, name):
                if module.split(".")[0] == "pathlib" and name in ("PosixPath", "WindowsPath"):
                    return pathlib.PurePosixPath if name == "PosixPath" else pathlib.PureWindowsPath
                return super().find_class(module, name)

        mod = types.ModuleType("pickle_any_os")
        mod.Unpickler, mod.load, mod.loads = AnyOS, pickle.load, pickle.loads
        return torch.load(path, map_location="cpu", weights_only=False, pickle_module=mod)


def _mlp(inp: int, hidden: int, out: int) -> nn.Sequential:'''
edit(root / "model" / "policy.py", [
    ("def _mlp(inp: int, hidden: int, out: int) -> nn.Sequential:", LOAD_FUNC),
    ("        ck = torch.load(path, map_location=\"cpu\", weights_only=False)\n",
     "        ck = load_checkpoint(path)  # path patch\n"),
], marker="path patch")
edit(root / "train" / "supervised.py", [
    ("from aifol.model.policy import Policy, loss_and_ranks\n",
     "from aifol.model.policy import Policy, load_checkpoint, loss_and_ranks  # path patch: load_checkpoint\n"),
    ("        ck = torch.load(args.init, map_location=\"cpu\", weights_only=False)\n",
     "        ck = load_checkpoint(args.init)  # path patch\n"),
], marker="path patch")
edit(root / "data" / "examples.py", [(
    "        w = getattr(self, \"claim_weight\", None)  # hao patch: per-claim sampling weights (train only)\n",
    "        rw = getattr(self, \"row_weight\", None)  # kind patch: per-decision weights (train only)\n"
    "        if rw is not None and split == \"train\":\n"
    "            return r[rng.choice(len(r), n, p=rw)]\n"
    "        w = getattr(self, \"claim_weight\", None)  # hao patch: per-claim sampling weights (train only)\n")],
    marker="kind patch")

# In-kind loss for kind-selective draws (marker "kindloss patch", 2026-11-18). A weights file may also have
# columns f_inst, f_split, f_cite: for a decision of that kind in that claim, the share of its draws that came from
# uniform sampling or from the kind-neutral part of a rule (loop/run_round.write_weights). A decision is trained
# with f * (softmax over all its candidates) + (1 - f) * (softmax over the candidates of its own kind only). Draws
# that over-represent one move kind then teach which move of that kind to make, but not that this kind is more
# often right (round 1 of v2_opus_s0: CITE-only draws from NAMED theorems moved NAMED INST p_cite 0.18 -> 0.43).
edit(root / "train" / "supervised.py", [
    ("    out.kind_mult = defaultdict(dict)\n",
     "    out.kind_mult = defaultdict(dict)\n"
     "    out.full_frac = defaultdict(dict)  # kindloss patch: part -> {claim: {move: share trained with the full loss}}\n"),
    ("                    out.kind_mult[row[\"part\"]][row[\"claim\"]] = {1: float(row[\"m_inst\"]), 2: float(row[\"m_cite\"]),\n"
     "                                                                4: float(row[\"m_split\"])}\n",
     "                    out.kind_mult[row[\"part\"]][row[\"claim\"]] = {1: float(row[\"m_inst\"]), 2: float(row[\"m_cite\"]),\n"
     "                                                                4: float(row[\"m_split\"])}\n"
     "                if row.get(\"f_inst\") not in (None, \"\"):  # kindloss patch\n"
     "                    out.full_frac[row[\"part\"]][row[\"claim\"]] = {1: float(row[\"f_inst\"]), 2: float(row[\"f_cite\"]),\n"
     "                                                                4: float(row[\"f_split\"])}\n"),
    ("def apply_weights(part: Part, w: dict[str, float], mult: dict | None = None) -> None:\n",
     "def apply_weights(part: Part, w: dict[str, float], mult: dict | None = None, full: dict | None = None) -> None:\n"),
    ("        part.row_weight = rw / rw.sum()\n",
     "        part.row_weight = rw / rw.sum()\n"
     "    part.full_frac = None  # kindloss patch: per decision row of the part, the share trained with the full loss\n"
     "    if full and len(p):\n"
     "        _, inv = np.unique(part.claim[r], return_inverse=True)\n"
     "        tab = np.ones((len(claims), 5))\n"
     "        for i, c in enumerate(claims):\n"
     "            for mv, x in (full.get(part.claim_names[c]) or {}).items():\n"
     "                tab[i, mv] = x\n"
     "        ff = np.ones(len(part.move))\n"
     "        ff[r] = tab[inv, part.move[r].astype(np.int64)]\n"
     "        part.full_frac = ff\n"),
    ("                              getattr(self._claim_w, \"kind_mult\", {}).get(part.name))  # kind patch\n",
     "                              getattr(self._claim_w, \"kind_mult\", {}).get(part.name),  # kind patch\n"
     "                              getattr(self._claim_w, \"full_frac\", {}).get(part.name))  # kindloss patch\n"),
    ("            loss, rank = loss_and_ranks(logits, batch, weighted=args.sampled_softmax)\n",
     "            ff = getattr(part, \"full_frac\", None)  # kindloss patch\n"
     "            loss, rank = loss_and_ranks(logits, batch, weighted=args.sampled_softmax,\n"
     "                                        full=None if ff is None else ff[batch.rows])\n"
     "            if ff is not None:\n"
     "                acc[\"full_frac\"].append(float(ff[batch.rows].mean()))\n"),
    ("            rec.update({f\"top1_{k}\": float(np.mean(acc[k])) for k in KINDS.values() if acc[k]})\n",
     "            if acc.get(\"full_frac\"):  # kindloss patch: mean share of the full loss since the last record\n"
     "                rec[\"full_frac\"] = round(float(np.mean(acc[\"full_frac\"])), 4)\n"
     "            rec.update({f\"top1_{k}\": float(np.mean(acc[k])) for k in KINDS.values() if acc[k]})\n"),
], marker="kindloss patch")
edit(root / "model" / "policy.py", [
    ("def loss_and_ranks(logits: torch.Tensor, batch: Batch, weighted: bool = False) -> tuple[torch.Tensor, torch.Tensor]:\n",
     "def loss_and_ranks(logits: torch.Tensor, batch: Batch, weighted: bool = False,\n"
     "                   full=None) -> tuple[torch.Tensor, torch.Tensor]:\n"),
    ("    nll = m + z.log() - logits[target]\n",
     "    nll = m + z.log() - logits[target]\n"
     "    if full is not None:  # kindloss patch: per decision, the share of the loss over all candidates; the rest\n"
     "        f = torch.as_tensor(np.asarray(full), device=dev, dtype=logits.dtype)  # is over its own kind's only\n"
     "        if bool((f < 1).any()):\n"
     "            ck = torch.cat([torch.full((len(batch.inst_dec),), 1, dtype=torch.long, device=dev),\n"
     "                            torch.full((len(batch.split_dec),), 4, dtype=torch.long, device=dev),\n"
     "                            torch.full((len(batch.cite_dec),), 2, dtype=torch.long, device=dev)])\n"
     "            same = ck == torch.as_tensor(batch.kind, dtype=torch.long, device=dev)[dec]\n"
     "            zk = z_in.masked_fill(~same, float(\"-inf\"))\n"
     "            mk = torch.full((b,), float(\"-inf\"), device=dev, dtype=logits.dtype).scatter_reduce(0, dec, zk, \"amax\")\n"
     "            sk = torch.zeros(b, device=dev, dtype=logits.dtype).scatter_add(0, dec, (zk - mk[dec]).exp())\n"
     "            nll = f * nll + (1 - f) * (mk + sk.log() - logits[target])\n"),
], marker="kindloss patch")

# Decision-level sampling with a calibrated move-kind prior (marker "focus patch", 2026-11-22).
# --focus FILE (JSON, see loop/aifol_focus.py, copied to aifol/train/focus.py): inside a drawn theorem, decisions
# are drawn in proportion to the multipliers of the rules their human move matches, and every candidate move gets
# log(its multiplier) added to its logit in the training loss, so the model's own logits keep the natural mix of
# move kinds (logit adjustment). The weights file may carry an `origin` column (rules on origin need it).
import shutil as _shutil

_shutil.copyfile(Path(__file__).resolve().parent / "aifol_focus.py", root / "train" / "focus.py")
edit(root / "train" / "supervised.py", [
    ("    out.full_frac = defaultdict(dict)  # kindloss patch: part -> {claim: {move: share trained with the full loss}}\n",
     "    out.full_frac = defaultdict(dict)  # kindloss patch: part -> {claim: {move: share trained with the full loss}}\n"
     "    out.origin = defaultdict(dict)  # focus patch: part -> {claim: origin}\n"),
    ("            if w > 0:\n                out[row[\"part\"]][row[\"claim\"]] = w\n",
     "            if w > 0:\n                out[row[\"part\"]][row[\"claim\"]] = w\n"
     "                if row.get(\"origin\"):  # focus patch\n"
     "                    out.origin[row[\"part\"]][row[\"claim\"]] = row[\"origin\"]\n"),
    ("def apply_weights(part: Part, w: dict[str, float], mult: dict | None = None, full: dict | None = None) -> None:\n",
     "def apply_weights(part: Part, w: dict[str, float], mult: dict | None = None, full: dict | None = None,\n"
     "                  focus=None, origins: dict | None = None) -> None:\n"),
    ("    part.full_frac = None  # kindloss patch: per decision row of the part, the share trained with the full loss\n",
     "    part.focus_origin = None  # focus patch: inside each claim, rows drawn in proportion to the focus multipliers\n"
     "    if focus and len(p):\n"
     "        _, inv = np.unique(part.claim[r], return_inverse=True)\n"
     "        part.focus_origin = focus.origin_by_claim(part, origins or {})\n"
     "        base = part.row_weight if part.row_weight is not None else part.claim_weight[inv] / count[inv]\n"
     "        rw = base * focus.row_mult(part, r, part.focus_origin)\n"
     "        before = np.bincount(inv, weights=base, minlength=len(claims))\n"
     "        after = np.bincount(inv, weights=rw, minlength=len(claims))\n"
     "        rw = rw * np.divide(before, after, out=np.zeros_like(before), where=after > 0)[inv]\n"
     "        part.row_weight = rw / rw.sum()\n"
     "    part.full_frac = None  # kindloss patch: per decision row of the part, the share trained with the full loss\n"),
    ("                 claim_w: dict | None = None):\n",
     "                 claim_w: dict | None = None, focus=None):\n"),
    ("        self._claim_w = claim_w  # hao patch: part name -> {claim name: weight}\n",
     "        self._claim_w = claim_w  # hao patch: part name -> {claim name: weight}\n"
     "        self._focus = focus  # focus patch\n"),
    ("                              getattr(self._claim_w, \"full_frac\", {}).get(part.name))  # kindloss patch\n",
     "                              getattr(self._claim_w, \"full_frac\", {}).get(part.name),  # kindloss patch\n"
     "                              self._focus, getattr(self._claim_w, \"origin\", {}).get(part.name))  # focus patch\n"),
    ("    ap.add_argument(\"--weights\", type=Path, help=\"hao patch: tsv(.gz) of part, claim, weight\")\n",
     "    ap.add_argument(\"--weights\", type=Path, help=\"hao patch: tsv(.gz) of part, claim, weight\")\n"
     "    ap.add_argument(\"--focus\", type=Path, help=\"focus patch: JSON of decision-level rules (aifol.train.focus); \"\n"
     "                    \"needs --weights\")\n"),
    ("    claim_w = read_weights(args.weights) if args.weights else None  # hao patch\n",
     "    claim_w = read_weights(args.weights) if args.weights else None  # hao patch\n"
     "    focus = None  # focus patch\n"
     "    if args.focus:\n"
     "        from aifol.train.focus import Focus\n"
     "        if claim_w is None:\n"
     "            raise SystemExit(\"--focus needs --weights\")\n"
     "        focus = Focus.read(args.focus) or None\n"
     "        print(f\"--focus: {len(focus.rules) if focus else 0} rules\", flush=True)\n"),
    ("args.max_width, args.cache, allowed, claim_w)", "args.max_width, args.cache, allowed, claim_w, focus)"),
    ("            ff = getattr(part, \"full_frac\", None)  # kindloss patch\n"
     "            loss, rank = loss_and_ranks(logits, batch, weighted=args.sampled_softmax,\n"
     "                                        full=None if ff is None else ff[batch.rows])\n",
     "            ff = getattr(part, \"full_frac\", None)  # kindloss patch\n"
     "            fo = getattr(part, \"focus_origin\", None)  # focus patch: logit adjustment of the candidates\n"
     "            adj = focus.candidate_offsets(part, batch, fo) if focus is not None and fo is not None else None\n"
     "            if adj is not None:\n"
     "                acc[\"focus_adj\"].append(float(np.abs(adj).mean()) if len(adj) else 0.0)\n"
     "            loss, rank = loss_and_ranks(logits, batch, weighted=args.sampled_softmax,\n"
     "                                        full=None if ff is None else ff[batch.rows], adj=adj)\n"),
    ("            if acc.get(\"full_frac\"):  # kindloss patch: mean share of the full loss since the last record\n",
     "            if acc.get(\"focus_adj\"):  # focus patch: mean |logit offset| over candidates since the last record\n"
     "                rec[\"focus_adj\"] = round(float(np.mean(acc[\"focus_adj\"])), 4)\n"
     "            if acc.get(\"full_frac\"):  # kindloss patch: mean share of the full loss since the last record\n"),
], marker="focus patch")
edit(root / "model" / "policy.py", [
    ("                   full=None) -> tuple[torch.Tensor, torch.Tensor]:\n",
     "                   full=None, adj=None) -> tuple[torch.Tensor, torch.Tensor]:\n"),
    ("    z_in = logits + torch.as_tensor(batch.log_weight, device=dev) if weighted else logits\n",
     "    z_in = logits + torch.as_tensor(batch.log_weight, device=dev) if weighted else logits\n"
     "    tgt = logits[target]\n"
     "    if adj is not None:  # focus patch: per candidate, log of how much more often moves like it are drawn\n"
     "        a = torch.as_tensor(np.asarray(adj), device=dev, dtype=logits.dtype)\n"
     "        z_in = z_in + a\n"
     "        tgt = tgt + a[target]\n"),
    ("    nll = m + z.log() - logits[target]\n", "    nll = m + z.log() - tgt\n"),
    ("            nll = f * nll + (1 - f) * (mk + sk.log() - logits[target])\n",
     "            nll = f * nll + (1 - f) * (mk + sk.log() - tgt)\n"),
], marker="focus patch")


# Model-mined hard negatives for CITE (marker "mine patch", 2026-11-25). --mined-negatives K (see
# loop/aifol_mine.py, copied to aifol/train/mine.py): K of the 32 hard CITE negatives of every training decision are
# the lemmas the current model scores highest for its goal (lemma table embedded once per part visit), the rest by
# literal overlap, and the random ones are drawn from the lemmas not already taken, each standing for an equal share
# of them. Without the flag, build_batch samples exactly as before.
_shutil.copyfile(Path(__file__).resolve().parent / "aifol_mine.py", root / "train" / "mine.py")
MINE_HELPER = '''def _complement(rng: np.random.Generator, n: int, excl: np.ndarray, k: int) -> np.ndarray:
    """mine patch: k draws, with replacement, uniform over 0..n-1 without the values in excl."""
    ex = np.unique(np.asarray(excl, dtype=np.int64))
    r = rng.integers(0, n - len(ex), k)
    return r + np.searchsorted(ex - np.arange(len(ex)), r, side="right")


def build_batch(part: Part, rows: np.ndarray, rng: np.random.Generator, *, num_fixed: int, cite_negatives: int = 63,
                hard_negatives: int = 32, max_inst: int = 2048, all_lemmas: bool = False,
                mined: list | None = None, overlap: np.ndarray | None = None) -> Batch:
'''
MINE_BRANCH = '''        if all_lemmas:
            lem = np.arange(n_lemmas)
            cite_w = np.zeros(n_lemmas, dtype=np.float32)
        elif mined is not None and n_lemmas > cite_negatives + 2:  # mine patch: hard = the model's top lemmas
            tgt = int(part.lemma[r]) if move == MoveKind.CITE else -1
            m = np.asarray(mined[d], dtype=np.int64)
            top = m[m != tgt][:hard_negatives]
            need = hard_negatives - len(top)
            if need > 0:  # the rest of the hard slots by overlap, as without mining
                ov = overlap[:, d]
                kk = min(need + len(top) + 1, n_lemmas)
                more = np.argpartition(-ov, kk - 1)[:kk]
                more = more[~np.isin(more, top) & (more != tgt)]
                top = np.concatenate([top, more[np.argsort(-ov[more], kind="stable")][:need]])
            excl = np.concatenate([top, [tgt]]) if tgt >= 0 else top
            n_rand = cite_negatives - len(top) + (tgt < 0)  # a non-CITE decision's slot 0 is a random one too
            rand = _complement(rng, n_lemmas, excl, n_rand)
            w = np.log((n_lemmas - len(np.unique(excl))) / n_rand)
            lem = np.concatenate([[tgt], top, rand]) if tgt >= 0 else np.concatenate([rand[:1], top, rand[1:]])
            cite_w = np.zeros(len(lem), dtype=np.float32)
            cite_w[1 + len(top):] = w
            if tgt < 0:
                cite_w[0] = w
'''
edit(root / "data" / "examples.py", [
    ("def build_batch(part: Part, rows: np.ndarray, rng: np.random.Generator, *, num_fixed: int, cite_negatives: int = 63,\n"
     "                hard_negatives: int = 32, max_inst: int = 2048, all_lemmas: bool = False) -> Batch:\n", MINE_HELPER),
    ("    overlap = part.overlap(goals)  # [lemmas, B]\n",
     "    overlap = part.overlap(goals) if overlap is None else overlap  # [lemmas, B]; mine patch: may be given\n"),
    ("        if all_lemmas:\n            lem = np.arange(n_lemmas)\n            cite_w = np.zeros(n_lemmas, dtype=np.float32)\n",
     MINE_BRANCH),
], marker="mine patch")
edit(root / "train" / "supervised.py", [
    ("    ap.add_argument(\"--no-sample-log\", action=\"store_true\", help=\"hao patch: do not write samples.parquet\")\n",
     "    ap.add_argument(\"--no-sample-log\", action=\"store_true\", help=\"hao patch: do not write samples.parquet\")\n"
     "    ap.add_argument(\"--mined-negatives\", type=int, default=0,\n"
     "                    help=\"mine patch: this many of the 32 hard CITE negatives are the lemmas the model scores \"\n"
     "                    \"highest (aifol.train.mine); 0: all 32 by overlap, as before\")\n"),
    ("    log = (args.run / \"log.jsonl\").open(\"a\")\n",
     "    miner = None  # mine patch\n"
     "    if args.mined_negatives:\n"
     "        from aifol.train.mine import Miner\n"
     "        miner = Miner(args.mined_negatives)\n"
     "        print(f\"--mined-negatives: {args.mined_negatives} of the hard CITE negatives by the model's scores\", flush=True)\n"
     "    log = (args.run / \"log.jsonl\").open(\"a\")\n"),
    ("            part = None  # memory patch: free the old part before taking the next\n",
     "            if miner is not None:  # mine patch: the old part's lemma table\n"
     "                miner.reset()\n"
     "            part = None  # memory patch: free the old part before taking the next\n"),
    ("        batch = build_batch(part, rows, rng, num_fixed=args.num_fixed)\n",
     "        mined = ov = None\n"
     "        if miner is not None:  # mine patch\n"
     "            goals = [part.goal(r) for r in rows]\n"
     "            ov = part.overlap(goals)\n"
     "            try:\n"
     "                mined = miner.mine(model, part, rows, goals, ov)\n"
     "            except RuntimeError as e:\n"
     "                if \"out of memory\" not in str(e).lower():\n"
     "                    raise\n"
     "                mined = None  # this step samples by overlap only\n"
     "                miner.reset()\n"
     "                gc.collect()\n"
     "                torch.cuda.empty_cache()\n"
     "                acc[\"mine_oom\"].append(step)\n"
     "        batch = build_batch(part, rows, rng, num_fixed=args.num_fixed, mined=mined, overlap=ov)\n"),
    ("            if acc.get(\"focus_adj\"):  # focus patch: mean |logit offset| over candidates since the last record\n",
     "            if miner is not None:  # mine patch: seconds spent mining since the last record\n"
     "                rec.update(miner.stats())\n"
     "                rec[\"mine_oom\"] = len(acc.get(\"mine_oom\", []))\n"
     "            if acc.get(\"focus_adj\"):  # focus patch: mean |logit offset| over candidates since the last record\n"),
], marker="mine patch")
