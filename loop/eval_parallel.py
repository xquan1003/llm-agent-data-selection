"""Scores a sample with several evaluate.py processes at once and merges their tables into the one table a single
evaluate.py process would write.

    python loop/eval_parallel.py --ckpt runs/X/model.pt --sample data/samples/diag.parquet --out runs/X/eval/diag.parquet

Adapted from the teammate's sharded evaluation script. They found that one
evaluate.py process keeps one CPU core busy building candidates while the GPU is mostly idle. Changes for this
machine (native Windows, 31 GB of memory; on Windows the GPU memory a process holds also counts against system
commit):
- Each shard reads only its own parts' lemma rows (evaluate.py --lemmas-of-sample), not the ~7M rows of the table.
- Each shard gives back PyTorch's cached GPU memory once it holds more than --cuda-cache-gb (evaluate.py's own
  default keeps up to 6 GB).
- Parts are dealt to the shards by decision count, largest first, each to the lightest shard. The teammate used
  hash(part) % K instead, which leaves the shards uneven.
- A new shard starts only while there is room: free physical memory >= --min-free-gb and commit headroom
  (CommitLimit - CommitTotal) >= --min-commit-gb, at least --stagger s after the previous start. If the headroom
  falls below --kill-commit-gb while more than one shard runs, the newest is stopped and queued again, and from
  then on no more shards run at once than are still running.

Memory. Before these savings one evaluate.py process peaked at 15-21 GB of commit, so two did not
fit next to the machine's usual programs. evaluate.py now reads only the rows it scores, embeds a part's lemmas once
and the witnesses in chunks: on round 8's diag one process peaks at about 8.5 GB and two together at about 16 GB.
The defaults follow from that: a second shard starts only while 12 GB of headroom are left with the first running
(its peak plus a margin), and a shard is stopped below 3 GB, polled every 2 s. With fewer than about 19 GB of
headroom at the start the run therefore goes on with one shard at a time. Eight shards per two processes, so that a
stopped shard loses a few minutes of work, not a quarter of the run.

Unchanged from theirs:
- A part is never split, and each decision is scored on its own, so the numbers do not change.
- A failed shard is rerun alone after the others, with batch 16, then 4, then 1. Its logs are kept as
  <out stem>_shard<k>.try<i>.log.
- The merge must hold every decision of the sample (under --where) exactly once. It is sorted by (part, row), which
  is the order evaluate.py writes.

After the merge the shard tables are deleted. Their logs are joined into <out>.log, which is where a single process
writes its log, and timings and memory peaks go to <out>.shards.json.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import psutil
import pyarrow as pa
import pyarrow.parquet as pq

import common  # noqa: F401  (paths)
import db
from common import PYTHON, ROOT, train_env

GB = 2 ** 30
BATCHES = (16, 4, 1)  # retries of a failed shard, alone


class _PerfInfo(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("CommitTotal", ctypes.c_size_t), ("CommitLimit", ctypes.c_size_t),
                ("CommitPeak", ctypes.c_size_t), ("PhysicalTotal", ctypes.c_size_t),
                ("PhysicalAvailable", ctypes.c_size_t), ("SystemCache", ctypes.c_size_t),
                ("KernelTotal", ctypes.c_size_t), ("KernelPaged", ctypes.c_size_t),
                ("KernelNonpaged", ctypes.c_size_t), ("PageSize", ctypes.c_size_t),
                ("HandleCount", ctypes.c_uint32), ("ProcessCount", ctypes.c_uint32), ("ThreadCount", ctypes.c_uint32)]


def machine() -> dict:
    """Free physical memory and commit headroom, in GB. Off Windows, commit headroom = free memory."""
    if sys.platform == "win32":
        pi = _PerfInfo()
        pi.cb = ctypes.sizeof(pi)
        ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb)
        p = pi.PageSize
        return {"free_gb": pi.PhysicalAvailable * p / GB, "commit_gb": (pi.CommitLimit - pi.CommitTotal) * p / GB}
    free = psutil.virtual_memory().available / GB
    return {"free_gb": free, "commit_gb": free}


def gpu_used_gb() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.split()
        return sum(float(x) for x in out) / 1024 if out else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def plan_shards(counts: list[tuple[str, int]], k: int) -> list[dict]:
    """Deals parts (name, decisions) to at most k shards, largest first, each to the shard with the fewest
    decisions so far (ties: the lower index). Returns the non-empty shards, biggest first."""
    k = max(1, min(k, len(counts)))
    shards = [{"parts": [], "decisions": 0} for _ in range(k)]
    for name, n in sorted(counts, key=lambda x: (-x[1], x[0])):
        s = min(range(k), key=lambda j: (shards[j]["decisions"], j))
        shards[s]["parts"].append(name)
        shards[s]["decisions"] += n
    out = [s for s in shards if s["parts"]]
    for s in out:
        s["parts"].sort()
    return sorted(out, key=lambda s: -s["decisions"])


def shard_where(where: str, parts: list[str]) -> str:
    names = ", ".join("'" + p.replace("'", "''") + "'" for p in parts)
    return f"({where}) and part in ({names})" if where else f"part in ({names})"


def merge(tables: list[pa.Table], want: int) -> pa.Table:
    """The shard tables as one, in evaluate.py's order; fails unless it holds `want` distinct decisions."""
    t = pa.concat_tables(tables, promote_options="default").sort_by([("part", "ascending"), ("row", "ascending")])
    keys = set(zip(t["part"].to_pylist(), t["row"].to_pylist()))
    if t.num_rows != want or len(keys) != want:
        raise RuntimeError(f"merged {t.num_rows} rows ({len(keys)} distinct decisions), the sample has {want}")
    return t


def run(ckpt: Path, sample: Path, out: Path, where: str = "", procs: int = 2, shards: int = 0, batch: int = 16,
        min_free_gb: float = 4.0, min_commit_gb: float = 12.0, kill_commit_gb: float = 3.0, stagger: float = 20.0,
        poll: float = 2.0, cuda_cache_gb: float = 1.0, script: Path | None = None, script_args: tuple = ()) -> Path:
    """script: the scorer each shard runs, evaluate.py unless a test passes a stand-in with the same arguments
    (script_args are appended to its command line)."""
    out = Path(out)
    script = script or ROOT / "loop" / "evaluate.py"
    out.parent.mkdir(parents=True, exist_ok=True)
    con = db.connect()
    cond = f"where {where}" if where else ""
    counts = db.rows(con, f"select part, count(*) from '{sample}' {cond} group by 1")
    want = sum(n for _, n in counts)
    plan = plan_shards(counts, shards or 4 * procs)
    stem = out.parent / out.stem
    for i, s in enumerate(plan):
        s.update(k=i, out=Path(f"{stem}_shard{i}.parquet"), log=Path(f"{stem}_shard{i}.log"), tries=[],
                 peak_private_gb=0.0, peak_rss_gb=0.0)
    t0 = time.time()
    stats = {"procs": procs, "shards": len(plan), "decisions": want, "min_free_gb": None, "min_commit_gb": None,
             "peak_gpu_gb": None, "peak_running": 0, "events": []}

    def note(msg: str) -> None:
        stats["events"].append(f"{time.time() - t0:.0f}s {msg}")
        print(f"[eval_parallel] {msg}", flush=True)

    def start(s: dict, b: int) -> dict:
        cmd = [str(PYTHON), "-u", str(script), "--ckpt", str(ckpt), "--sample", str(sample),
               "--out", str(s["out"]), "--where", shard_where(where, s["parts"]), "--batch", str(b),
               "--lemmas-of-sample", "--cuda-cache-gb", str(cuda_cache_gb), *map(str, script_args)]
        f = s["log"].open("w")
        p = subprocess.Popen(cmd, cwd=ROOT, env=train_env(), stdout=f, stderr=subprocess.STDOUT)
        s["tries"].append({"batch": b, "start": round(time.time() - t0)})
        return {"s": s, "p": p, "f": f, "t": time.time(), "ps": psutil.Process(p.pid)}

    def watch(running: dict, last_gpu: list) -> dict:
        m = machine()
        for key, val in (("min_free_gb", m["free_gb"]), ("min_commit_gb", m["commit_gb"])):
            stats[key] = val if stats[key] is None else min(stats[key], val)
        if time.time() - last_gpu[0] >= 10:
            g = gpu_used_gb()
            if g is not None:
                stats["peak_gpu_gb"] = max(stats["peak_gpu_gb"] or 0.0, g)
            last_gpu[0] = time.time()
        for r in running.values():
            try:
                mi = r["ps"].memory_info()
                r["s"]["peak_rss_gb"] = max(r["s"]["peak_rss_gb"], mi.rss / GB)
                r["s"]["peak_private_gb"] = max(r["s"]["peak_private_gb"], getattr(mi, "private", mi.rss) / GB)
            except psutil.Error:
                pass
        return m

    def finish(r: dict, ok: bool, why: str = "") -> None:
        r["f"].close()
        s, tr = r["s"], r["s"]["tries"][-1]
        tr.update(seconds=round(time.time() - r["t"]), ok=ok, why=why)
        if not ok:
            keep = Path(f"{stem}_shard{s['k']}.try{len(s['tries'])}.log")
            s["log"].replace(keep)
            s["out"].unlink(missing_ok=True)

    pending, retry, running, last_start, last_gpu = deque(plan), [], {}, 0.0, [0.0]
    limit = procs  # lowered when a shard has to be stopped for memory
    note(f"{want} decisions in {len(plan)} shards, at most {procs} at once")
    while pending or running:
        m = watch(running, last_gpu)
        if len(running) > 1 and m["commit_gb"] < kill_commit_gb:
            k = max(running, key=lambda j: running[j]["t"])
            r = running.pop(k)
            r["p"].kill()
            r["p"].wait()
            finish(r, False, f"stopped: commit headroom {m['commit_gb']:.1f} GB")
            pending.appendleft(r["s"])
            limit = len(running)
            note(f"shard {k} stopped, commit headroom {m['commit_gb']:.1f} GB; queued again, at most {limit} at once "
                 f"from now on")
        for k in list(running):
            rc = running[k]["p"].poll()
            if rc is None:
                continue
            r = running.pop(k)
            ok = rc == 0 and r["s"]["out"].exists()
            finish(r, ok, "" if ok else f"exit {rc}")
            if not ok:
                retry.append(r["s"])
                note(f"shard {k} failed (exit {rc}); it reruns alone at the end")
        room = m["free_gb"] >= min_free_gb and m["commit_gb"] >= min_commit_gb
        if pending and len(running) < limit and time.time() - last_start >= stagger and (room or not running):
            s = pending.popleft()
            running[s["k"]] = start(s, batch)
            last_start = time.time()
            stats["peak_running"] = max(stats["peak_running"], len(running))
        time.sleep(poll)
    for s in retry:
        for b in BATCHES:
            note(f"shard {s['k']} alone, batch {b}")
            r = start(s, b)
            while r["p"].poll() is None:
                watch({0: r}, last_gpu)
                time.sleep(poll)
            ok = r["p"].returncode == 0 and s["out"].exists()
            finish(r, ok, "" if ok else f"exit {r['p'].returncode}")
            if ok:
                break
        else:
            raise RuntimeError(f"eval_parallel: shard {s['k']} failed with every batch size; logs next to {out}")
    table = merge([pq.read_table(s["out"]) for s in plan], want)
    pq.write_table(table, out, compression="zstd")
    with out.with_suffix(".log").open("w", encoding="utf-8") as f:
        f.write(f"eval_parallel: {want} decisions, {len(plan)} shards, at most {procs} at once\n")
        for s in plan:
            f.write(f"\n===== shard {s['k']}: {len(s['parts'])} parts, {s['decisions']} decisions =====\n")
            f.write(s["log"].read_text(encoding="utf-8", errors="replace"))
            s["log"].unlink()
            s["out"].unlink()
        f.write(f"\nmerged {want} decisions into {out} in {time.time() - t0:.0f} s\n")
    stats["seconds"], stats["limit_at_end"] = round(time.time() - t0), limit
    stats["per_shard"] = [{k: s[k] for k in ("k", "decisions", "tries", "peak_private_gb", "peak_rss_gb")}
                          | {"parts": len(s["parts"])} for s in plan]
    out.with_suffix(".shards.json").write_text(json.dumps(stats, indent=1))
    note(f"merged {want} decisions in {stats['seconds']} s")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--where", default="")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--shards", type=int, default=0, help="default: 4 x procs")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--min-free-gb", type=float, default=4.0)
    ap.add_argument("--min-commit-gb", type=float, default=12.0)
    ap.add_argument("--kill-commit-gb", type=float, default=3.0)
    ap.add_argument("--stagger", type=float, default=20.0)
    ap.add_argument("--cuda-cache-gb", type=float, default=1.0)
    a = ap.parse_args()
    run(a.ckpt, a.sample, a.out, a.where, a.procs, a.shards, a.batch, a.min_free_gb, a.min_commit_gb,
        a.kill_commit_gb, a.stagger, cuda_cache_gb=a.cuda_cache_gb)


if __name__ == "__main__":
    main()
