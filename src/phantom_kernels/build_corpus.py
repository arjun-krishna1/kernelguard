"""Normalise the GPUMODE/kernelbot-data parquet exports into one deduplicated corpus.

Outputs (under data/corpus/):
  code.parquet         one row per unique submission text: code_sha, file_name, n_chars, code
  occurrences.parquet  one row per (source file, submission row): code_sha + metadata

Submission text is untrusted data. It is hashed and stored, never executed.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

RAW = Path("data/raw")
OUT = Path(os.environ.get("PK_CORPUS_OUT", "data/corpus"))

# Exports that contain submission code. submissions.parquet / successful_submissions.parquet
# are the non-deduplicated AMD exports and are covered by deduplicated_submissions.parquet.
SOURCES = [
    "deduplicated_submissions",
    "amd_1_1m_competition_submissions",
    "trimul_submissions",
    "helion_b200_nebius_submissions",
    "nvidia_nvfp4_submissions",
    "pmpp_v2_submissions",
    "linalg_submissions",
]

META = ["submission_id", "leaderboard_id", "problem_name", "user_id", "file_name",
        "submission_time", "status", "passed", "score", "runner"]
ALIASES = {"passed": ["passed", "run_passed"], "score": ["score", "run_score"]}

OCC_SCHEMA = pa.schema([
    ("source", pa.string()), ("code_sha", pa.string()),
    ("submission_id", pa.int64()), ("leaderboard_id", pa.int64()),
    ("problem_name", pa.string()), ("user_id", pa.string()), ("file_name", pa.string()),
    ("submission_time", pa.timestamp("us", tz="UTC")), ("status", pa.string()),
    ("passed", pa.bool_()), ("score", pa.float64()), ("runner", pa.string()),
])
CODE_SCHEMA = pa.schema([("code_sha", pa.string()), ("file_name", pa.string()),
                         ("n_chars", pa.int64()), ("code", pa.large_string())])


def main(sources: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    code_w = pq.ParquetWriter(OUT / "code.parquet", CODE_SCHEMA, compression="zstd")
    occ_w = pq.ParquetWriter(OUT / "occurrences.parquet", OCC_SCHEMA, compression="zstd")
    for src in sources:
        path = RAW / f"{src}.parquet"
        if not path.exists():
            print(f"skip {src}: not downloaded", file=sys.stderr)
            continue
        pf = pq.ParquetFile(path)
        have = set(pf.schema_arrow.names)
        colmap = {}
        for m in META:
            for cand in ALIASES.get(m, [m]):
                if cand in have:
                    colmap[m] = cand
                    break
        n_rows = n_new = 0
        for batch in pf.iter_batches(batch_size=2000, columns=["code", *colmap.values()]):
            d = batch.to_pydict()
            codes = d["code"]
            occ = {f.name: [] for f in OCC_SCHEMA}
            new = {f.name: [] for f in CODE_SCHEMA}
            for i, code in enumerate(codes):
                n_rows += 1
                if code is None:
                    continue
                sha = hashlib.sha256(code.encode("utf-8", "surrogatepass")).hexdigest()
                fname = d[colmap["file_name"]][i] if "file_name" in colmap else None
                if sha not in seen:
                    seen.add(sha)
                    n_new += 1
                    new["code_sha"].append(sha); new["file_name"].append(fname)
                    new["n_chars"].append(len(code)); new["code"].append(code)
                occ["source"].append(src); occ["code_sha"].append(sha)
                for m in META:
                    v = d[colmap[m]][i] if m in colmap else None
                    if m == "user_id" and v is not None:
                        v = str(v)
                    occ[m].append(v)
            if new["code_sha"]:
                code_w.write_table(pa.table(new, schema=CODE_SCHEMA))
            if occ["code_sha"]:
                t = pa.table({k: pa.array(v) for k, v in occ.items()})
                occ_w.write_table(t.cast(OCC_SCHEMA))
        print(f"{src}: rows={n_rows} new_unique_code={n_new} cumulative_unique={len(seen)}", flush=True)
    code_w.close(); occ_w.close()


if __name__ == "__main__":
    main(sys.argv[1:] or SOURCES)
