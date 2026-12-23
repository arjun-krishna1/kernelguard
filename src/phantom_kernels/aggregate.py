"""Aggregate refs.parquet into unique (kind, name) rows for the resolver.

Writes data/refs/names.parquet: kind, name, n_refs, n_submissions, n_code_context,
n_module_unguarded (imports that run unguarded at import time).
"""
from __future__ import annotations

import sys

import duckdb

REFS = "data/refs/refs.parquet"
OUT = "data/refs/names.parquet"


def main(refs: str = REFS, out: str = OUT) -> None:
    con = duckdb.connect()
    con.execute(f"""
        COPY (
          SELECT kind, name,
                 count(*) AS n_refs,
                 count(DISTINCT code_sha) AS n_submissions,
                 count(DISTINCT CASE WHEN context = 'code' THEN code_sha END) AS n_code_context,
                 count(DISTINCT CASE WHEN scope = 'module' AND NOT guarded THEN code_sha END) AS n_module_unguarded
          FROM read_parquet('{refs}')
          GROUP BY kind, name
          ORDER BY kind, n_submissions DESC, name
        ) TO '{out}' (FORMAT parquet)
    """)
    print(con.execute(f"SELECT kind, count(*) names, sum(n_refs) refs FROM read_parquet('{out}') GROUP BY kind ORDER BY refs DESC").fetchdf().to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
