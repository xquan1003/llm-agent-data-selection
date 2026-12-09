"""Paths and small helpers shared by the loop's scripts. Run everything from the project folder with
the cs224v conda env; `import common` sets up the ai-fol copy on sys.path."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRACES = ROOT / "isa_traces" / "isa_all_but_constructible"
DATA = ROOT / "data"
TABLES = DATA / "tables"
SAMPLES = DATA / "samples"
CACHE = DATA / "cache"
RUNS = ROOT / "runs"
SPLIT_FILE = DATA / "split.tsv.gz"
PYTHON = sys.executable

sys.path.insert(0, str(ROOT / "ai-fol" / "python"))
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("AIFOL_SPLIT", str(SPLIT_FILE))
os.environ.setdefault("AIFOL_SPLIT_COLUMN", "agent_split")

MOVE_NAME = {1: "INST", 2: "CITE", 3: "CUT", 4: "SPLIT"}


def part_names() -> list[str]:
    return sorted(p.name for p in TRACES.iterdir() if (p / "claims.arrow").exists())


def read_arrow(part: str, table: str, columns: list[str] | None = None):
    """A trace table of a part; only `columns` when given. The files are compressed, so a column costs memory once
    read: only those in `columns` are decompressed."""
    import pyarrow as pa
    import pyarrow.ipc as ipc
    with pa.memory_map(str(TRACES / part / f"{table}.arrow")) as f:
        if not columns:
            return ipc.open_file(f).read_all()
        names = ipc.open_file(f).schema.names
        opts = ipc.IpcReadOptions(included_fields=[names.index(c) for c in columns])
        return ipc.open_file(f, options=opts).read_all().select(columns)


def train_env() -> dict:
    env = dict(os.environ)
    # loop/nowmi/sitecustomize.py keeps Python's platform module away from a hung WMI service
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "loop" / "nowmi"), str(ROOT / "ai-fol" / "python")])
    return env
