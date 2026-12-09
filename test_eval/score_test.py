"""Score the held-out test decision sample with each named checkpoint (one at a time, eval_parallel with 2
processes, as the rounds do) and write the totals next to the per-decision table.

    python test_eval/score_test.py NAME=CKPT [NAME=CKPT ...]
"""
import json
import sys
import time
from pathlib import Path

import run_round as R

HERE = Path(__file__).resolve().parent
SAMPLE = HERE / "test.parquet"
for arg in sys.argv[1:]:
    name, ckpt = arg.split("=", 1)
    out = HERE / "scores" / f"{name}.parquet"
    js = out.with_suffix(".json")
    if js.exists():
        print(name, "done already", flush=True)
        continue
    t0 = time.time()
    R.evaluate(Path(ckpt), SAMPLE, out)
    o = R.overview(out)
    o["ckpt"], o["minutes"] = ckpt, round((time.time() - t0) / 60, 1)
    js.write_text(json.dumps(o, indent=1))
    print(name, "score", round(o["score"], 4), "named", round(o["score_named"], 4), o["minutes"], "min", flush=True)
