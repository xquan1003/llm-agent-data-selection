"""Every DuckDB call of the loop goes through this file.

DuckDB has two result APIs: `con.sql(q)` returns a relation, `con.execute(q)` a cursor, and their method names
differ and change between major versions (duckdb 2.0 dropped `relation.fetchone()` and renamed the cursor's
`fetch_arrow_table()` to `to_arrow_table()`). The loop uses only the cursor API, only through these helpers, so
a future change is fixed here once. `loop/test_db.py` exercises every caller on real tables.
"""
from __future__ import annotations

import duckdb

Error = duckdb.Error


def connect() -> duckdb.DuckDBPyConnection:
    return duckdb.connect()


def run(con: duckdb.DuckDBPyConnection, q: str, params: list | None = None) -> None:
    """A statement whose result is not needed (create table, set ...)."""
    con.execute(q, params) if params is not None else con.execute(q)


def rows(con: duckdb.DuckDBPyConnection, q: str, params: list | None = None) -> list[tuple]:
    cur = con.execute(q, params) if params is not None else con.execute(q)
    return cur.fetchall()


def one(con: duckdb.DuckDBPyConnection, q: str, params: list | None = None) -> tuple | None:
    cur = con.execute(q, params) if params is not None else con.execute(q)
    return cur.fetchone()


def scalar(con: duckdb.DuckDBPyConnection, q: str, params: list | None = None):
    r = one(con, q, params)
    return None if r is None else r[0]


def head(con: duckdb.DuckDBPyConnection, q: str, n: int) -> tuple[list[str], list[tuple]]:
    """Column names and at most n rows."""
    cur = con.execute(q)
    cols = [d[0] for d in cur.description]
    return cols, cur.fetchmany(n)


def dicts(con: duckdb.DuckDBPyConnection, q: str) -> list[dict]:
    cur = con.execute(q)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def arrow(con: duckdb.DuckDBPyConnection, q: str):
    cur = con.execute(q)
    for name in ("to_arrow_table", "fetch_arrow_table", "arrow"):  # newest name first
        f = getattr(cur, name, None)
        if f is not None:
            return f()
    raise AttributeError("this duckdb version has no Arrow export on a cursor")


def frame(con: duckdb.DuckDBPyConnection, q: str):
    cur = con.execute(q)
    return cur.df() if hasattr(cur, "df") else cur.fetchdf()
