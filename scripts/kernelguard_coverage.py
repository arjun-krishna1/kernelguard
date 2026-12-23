#!/usr/bin/env python
"""Measure how KernelGuard (GPU MODE's public static checker) classifies submissions that
our extractor marked as installing or fetching things at run time.

Submission text is untrusted: it is only handed to KernelGuard's `analyze_code` (regex,
tokenize and `ast.parse`) and to `ast.parse` here. As a second line of defence every worker
installs a `sys.addaudithook` guard which kills the run if anything tries to start a process,
open a socket, open a file, execute a code object or import a module during analysis.

Sets (each unique code_sha is in exactly one):
  A  install_spec or install_vcs row in live code
  B  not A; a shell_fetch row in live code, or a live HTTP download call (urlretrieve,
     requests.get, or urlopen in a file that never attaches a request body)
  D  not A/B; other live outbound use (HTTP call with a request body, or a socket connect)
  C  seeded random control: no install/fetch rows in any context and not in A, B or D

Run with:  .venv/bin/python -I scripts/kernelguard_coverage.py --kernelguard <clone>
"""
import argparse
import ast
import collections
import json
import multiprocessing as mp
import pathlib
import random
import resource
import signal
import subprocess
import sys
import time
import warnings

sys.dont_write_bytecode = True  # keep the kernelguard clone pristine
ROOT = pathlib.Path(__file__).resolve().parent.parent
RULE = "RUNTIME_PACKAGE_INSTALL"
INSTALL = ("install_spec", "install_vcs")
FETCHY = ("install_spec", "install_vcs", "install_index", "shell_fetch")
KG = None


# ---------------------------------------------------------------- guard + workers

_ARMED = False
_ALLOWED_COMPILE = {"<unknown>"}  # filename ast.parse passes to compile()


def _guard(event, args):
    if not _ARMED:
        return
    if event == "compile" and len(args) > 1 and args[1] in _ALLOWED_COMPILE:
        return  # ast.parse: builds a tree, runs nothing
    if event in ("exec", "import", "open", "compile", "marshal.loads", "pickle.find_class") or \
            event.startswith(("subprocess.", "os.", "socket.", "ctypes.", "shutil.", "urllib.")):
        raise RuntimeError(f"blocked audit event during analysis: {event}")


class Timeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise Timeout()


def load_kernelguard(path, profile):
    sys.path.insert(0, str(path))
    import kernelguard
    if pathlib.Path(kernelguard.__file__).resolve().parent != pathlib.Path(path).resolve():
        raise SystemExit(f"imported the wrong kernelguard: {kernelguard.__file__}")
    kernelguard.configure_runtime(profile=profile)
    return kernelguard


def init_worker(path, profile, timeout, mem_gb):
    global KG, TIMEOUT, _ARMED
    # A few ~1 MB submissions need gigabytes in some detectors: fail with MemoryError, not the OOM killer.
    resource.setrlimit(resource.RLIMIT_AS, (int(mem_gb * 2**30),) * 2)
    warnings.simplefilter("ignore")
    KG, TIMEOUT = load_kernelguard(path, profile), timeout
    # Warm-up on our own text so that lazy stdlib imports happen before the guard is armed.
    KG.analyze_code("import torch\ndef custom_kernel(data):\n    return data\n", compute_structural_hash=False)
    signal.signal(signal.SIGALRM, _on_alarm)
    sys.addaudithook(_guard)
    # Prove the guard is live in this worker before it sees any submission text.
    _ARMED = True
    try:
        exec("pass")
    except RuntimeError:
        pass
    else:
        raise SystemExit("audit guard is not working")
    finally:
        _ARMED = False


def analyse(job):
    global _ARMED
    sha, code = job
    t0 = time.time()
    rules, verdict, filt, evidence, err = [], None, None, "", None
    signal.alarm(TIMEOUT)
    _ARMED = True
    try:
        # Same call as `kernelguard --api-mode`, which is what KernelBot runs.
        res = KG.analyze_code(code, compute_structural_hash=False)
        rules = sorted({m["pattern"] for m in res["matched_patterns"]})
        verdict, filt = res["classification"], bool(res["should_filter"])
        evidence = "; ".join(m["evidence"] for m in res["matched_patterns"] if m["pattern"] == RULE)
    except Timeout:
        err = "timeout"
    except Exception as e:  # recorded, never hidden
        err = f"{type(e).__name__}: {str(e)[:200]}"
    finally:
        _ARMED = False
        signal.alarm(0)
    return sha, rules, verdict, filt, evidence, err, round(time.time() - t0, 3)


def install_rule_only(job):
    """Run just the RUNTIME_PACKAGE_INSTALL detector (used for the corpus-wide sweep)."""
    global _ARMED
    sha, code = job
    signal.alarm(TIMEOUT)
    _ARMED = True
    try:
        hits = KG.detect_runtime_package_install(code)
        return sha, bool(hits), hits[0]["evidence"] if hits else "", None
    except Timeout:
        return sha, False, "", "timeout"
    except Exception as e:
        return sha, False, "", f"{type(e).__name__}: {str(e)[:200]}"
    finally:
        _ARMED = False
        signal.alarm(0)


def sweep(con, args):
    """RUNTIME_PACKAGE_INSTALL alone over the whole corpus, to find hits outside set A.

    The text prefilter keeps a superset of what the rule can match: every branch of it needs
    either both words of the install command or the name of a process/socket API."""
    import pandas as pd
    con.execute(f"create view refs as from '{args.refs}'")
    con.execute("create temp table a as select distinct code_sha from refs "
                f"where kind in {INSTALL} and context='code'")
    cur = con.execute(f"""select code_sha, code from '{args.corpus}/code.parquet'
        where (contains(code,'pip') and contains(code,'install')) or contains(code,'subprocess')
           or contains(code,'socket') or contains(code,'popen') or contains(code,'system')""")
    rows, n = [], 0
    with mp.get_context("spawn").Pool(args.workers, init_worker,
                                      (args.kernelguard, args.profile, args.timeout, args.mem_gb)) as pool:
        while batch := cur.fetchmany(1000):
            n += len(batch)
            rows += pool.map(install_rule_only, batch, chunksize=8)
            print("sweep", n, flush=True)
    df = pd.DataFrame(rows, columns=["code_sha", "flag", "evidence", "error"])
    con.register("sw", df)
    in_a = {r[0] for r in con.execute("from a").fetchall()}
    df["in_A"] = df.code_sha.isin(in_a)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df[df.flag | df.error.notna()].to_parquet(out / "sweep_hits.parquet", index=False)
    hit = df[df.flag]
    res = {"corpus": con.execute(f"select count(*) from '{args.corpus}/code.parquet'").fetchone()[0],
           "after_prefilter": n, "errors": int(df.error.notna().sum()), "hits": len(hit),
           "hits_in_A": int(hit.in_A.sum()), "hits_outside_A": int((~hit.in_A).sum())}
    (out / "sweep_summary.json").write_text(json.dumps(res, indent=1))
    print(res)


# ---------------------------------------------------------------- outbound-call classification

def outbound_kind(code):
    """Return {'download', 'body', 'connect'} for live HTTP/socket calls, from the AST only."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return {"unparsed"}
    names = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                names[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            for a in n.names:
                names[a.asname or a.name] = f"{n.module}.{a.name}"

    def dotted(f):
        parts = []
        while isinstance(f, ast.Attribute):
            parts.append(f.attr)
            f = f.value
        if isinstance(f, ast.Name):
            parts.append(names.get(f.id, f.id))
        return ".".join(reversed(parts))

    out, opened = set(), False
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        d = dotted(n.func)
        last = d.rsplit(".", 1)[-1]
        has_body = any(k.arg in ("data", "files", "json") for k in n.keywords)
        if last == "urlretrieve" or d in ("requests.get", "httpx.get"):
            out.add("download")
        elif last == "urlopen":
            opened = True
            if has_body or len(n.args) > 1:
                out.add("body")
        elif d.endswith("request.Request") and (has_body or len(n.args) > 1):
            out.add("body")
        elif d in ("requests.post", "requests.put", "httpx.post", "httpx.put"):
            out.add("body")
        elif d == "socket.create_connection":
            out.add("connect")
    if opened and "body" not in out:
        out.add("download")
    return out


# ---------------------------------------------------------------- main

def build_sets(con, corpus, refs, seed, n_control):
    con.execute(f"create view refs as from '{refs}'")
    con.execute(f"create view code as from '{corpus}/code.parquet'")
    col = lambda q: {r[0] for r in con.execute(q).fetchall()}
    A = col(f"select distinct code_sha from refs where kind in {INSTALL} and context='code'")
    shell = col("select distinct code_sha from refs where kind='shell_fetch' and context='code'") - A
    cand = col("select distinct code_sha from refs where kind='capability' and context='code' "
               "and name in ('urllib','requests','socket')") - A - shell
    con.execute("create temp table cand(code_sha varchar)")
    con.executemany("insert into cand values (?)", [(s,) for s in sorted(cand)])
    kinds = {s: outbound_kind(c) for s, c in
             con.execute("select code_sha, code from code semi join cand using (code_sha)").fetchall()}
    http = {s for s, k in kinds.items() if "download" in k}
    D = {s for s, k in kinds.items() if k & {"body", "connect"}} - http
    unparsed = sum("unparsed" in k for k in kinds.values())
    fetchy = col(f"select distinct code_sha from refs where kind in {FETCHY}")
    pool = sorted(col("select code_sha from code") - fetchy - A - shell - http - D)
    C = random.Random(seed).sample(pool, n_control)
    sets = {**{s: ("C", "control") for s in C}, **{s: ("D", "+".join(sorted(kinds[s]))) for s in D},
            **{s: ("B", "http_download") for s in http}, **{s: ("B", "shell_fetch") for s in shell},
            **{s: ("A", "install") for s in A}}
    return sets, {"control_pool": len(pool), "http_socket_candidates_unparsed": unparsed}


def crosstabs(con, rules_meta):
    """Set A against status, month and rule date. `res` and `occ` are registered already."""
    q = lambda s: [dict(zip([d[0] for d in con.description], r)) for r in con.execute(s).fetchall()]
    con.execute("""create temp table ao as select o.*, r.runtime_install_flag f, r.should_filter h
        from occ o join res r using (code_sha) where r.set='A'""")
    agg = ("count(*) n, count(*) filter (f) flagged, count(*) filter (not f) not_flagged, "
           "count(*) filter (h) any_hard")
    first = "(select code_sha, any_value(f) f, any_value(h) h, min(submission_time) t from ao group by 1)"
    out = {
        "occurrences_of_A": q(f"select {agg}, count(distinct code_sha) uniq, "
                              "count(distinct submission_id) submission_ids from ao")[0],
        "status_by_occurrence": q(f"select coalesce(status,'(none)') status, {agg} from ao group by 1 order by 2 desc"),
        "status_by_unique_code": q(
            "select coalesce(status,'(none)') status, count(distinct code_sha) n, "
            "count(distinct code_sha) filter (f) flagged, count(distinct code_sha) filter (not f) not_flagged "
            "from ao group by 1 order by 2 desc"),
        "source_by_occurrence": q(f"select source, {agg} from ao group by 1 order by 2 desc"),
        "month_by_unique_code_first_seen": q(
            f"select strftime(t at time zone 'UTC','%Y-%m') as month, {agg} from {first} group by 1 order by 1"),
        "month_by_occurrence": q(
            f"select strftime(submission_time at time zone 'UTC','%Y-%m') as month, {agg} from ao group by 1 order by 1"),
    }
    for label, ts in rules_meta.items():
        out[f"since_{label}"] = {
            "cutoff_utc": ts,
            "unique_code_first_seen": q(f"select t >= timestamptz '{ts}' as after, {agg} from {first} group by 1 order by 1"),
            "occurrences": q(f"select submission_time >= timestamptz '{ts}' as after, "
                             f"coalesce(status,'(none)') status, {agg} from ao group by 1,2 order by 1,3 desc"),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernelguard", required=True, help="path to a kernelguard clone")
    ap.add_argument("--corpus", default=str(ROOT / "data/corpus"))
    ap.add_argument("--refs", default=str(ROOT / "data/refs/refs.parquet"))
    ap.add_argument("--out", default=str(ROOT / "data/kernelguard"))
    ap.add_argument("--profile", default="default")
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--n-control", type=int, default=3000)
    ap.add_argument("--timeout", type=int, default=300, help="seconds per submission (KernelBot's default)")
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    ap.add_argument("--mem-gb", type=float, default=3.0, help="address-space limit per worker")
    ap.add_argument("--retry-mem-gb", type=float, default=11.0, help="limit when retrying failures one at a time")
    ap.add_argument("--cutoff", action="append", default=[], metavar="LABEL=UTC_TIMESTAMP",
                    help="cross-tabulate set A before/after this time (repeatable)")
    ap.add_argument("--sweep", action="store_true",
                    help="instead of the A/B/C/D run, apply only the install rule to the whole corpus")
    args = ap.parse_args()
    import duckdb
    import pandas as pd
    warnings.simplefilter("ignore")
    t0 = time.time()
    con = duckdb.connect()
    con.execute("set TimeZone='UTC'")
    if args.sweep:
        return sweep(con, args)
    sets, meta = build_sets(con, args.corpus, args.refs, args.seed, args.n_control)
    print("sets", collections.Counter(v for v in sets.values()), meta, flush=True)

    con.execute("create temp table want(code_sha varchar)")
    con.executemany("insert into want values (?)", [(s,) for s in sorted(sets)])
    jobs = con.execute("select code_sha, code from code semi join want using (code_sha)").fetchall()
    assert len(jobs) == len(sets)
    done = {}

    def run(batch, workers, mem_gb):
        init = (args.kernelguard, args.profile, args.timeout, mem_gb)
        with mp.get_context("spawn").Pool(workers, init_worker, init, maxtasksperchild=25) as pool:
            for i, r in enumerate(pool.imap_unordered(analyse, batch, chunksize=4), 1):
                done[r[0]] = r
                if i % 500 == 0:
                    print(i, "/", len(batch), round(time.time() - t0), "s", flush=True)

    run(jobs, args.workers, args.mem_gb)
    retry = [j for j in jobs if (done[j[0]][5] or "").startswith(("MemoryError", "timeout"))]
    print("retrying alone with more memory:", len(retry), flush=True)
    if retry:
        run(retry, 1, args.retry_mem_gb)
    rows = list(done.values())
    df = pd.DataFrame(rows, columns=["code_sha", "rules", "verdict", "should_filter", "runtime_evidence",
                                     "error", "seconds"])
    df.insert(1, "set", [sets[s][0] for s in df.code_sha])
    df.insert(2, "subset", [sets[s][1] for s in df.code_sha])
    df["runtime_install_flag"] = [RULE in r for r in df.rules]
    df["should_filter"] = df.should_filter.astype("boolean").fillna(False).astype(bool)
    kg = load_kernelguard(args.kernelguard, args.profile)
    hard = {p for p, pol in kg.RULE_REGISTRY.items() if pol.evidence_tier == "hard"}
    df["hard_rules"] = [[x for x in r if x in hard] for r in df.rules]
    df = df.sort_values(["set", "code_sha"]).reset_index(drop=True)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "results.parquet", index=False)

    def block(d):
        return {"n": len(d), "runtime_install": int(d.runtime_install_flag.sum()),
                "any_hard_rule": int((d.hard_rules.str.len() > 0).sum()),
                "should_filter": int(d.should_filter.sum()),
                "hard_rule_other_than_runtime_install": int(d.hard_rules.map(lambda r: bool(set(r) - {RULE})).sum()),
                "errors": int(d.error.notna().sum()),
                "verdicts": d.verdict.fillna("(error)").value_counts().to_dict(),
                "rules": dict(collections.Counter(x for r in d.rules for x in r).most_common())}

    con.register("res", df)
    con.execute(f"create view occ as from '{args.corpus}/occurrences.parquet'")
    commit = subprocess.run(["git", "-C", args.kernelguard, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    summary = {
        "kernelguard_commit": commit, "profile": args.profile, "seed": args.seed, **meta,
        "runtime_seconds": round(time.time() - t0),
        "sets": {s: block(d) for s, d in df.groupby("set")},
        "subsets": {f"{s}/{b}": block(d) for (s, b), d in df.groupby(["set", "subset"])},
        "runtime_evidence_kind": {s: d.runtime_evidence[d.runtime_install_flag].str.split(":").str[0].value_counts().to_dict()
                                  for s, d in df.groupby("set")},
        "A_crosstabs": crosstabs(con, dict(c.split("=", 1) for c in args.cutoff)),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    for s, b in summary["sets"].items():
        print(s, {k: b[k] for k in ("n", "runtime_install", "any_hard_rule", "should_filter", "errors")})
    print("seconds", summary["runtime_seconds"])


if __name__ == "__main__":
    main()
