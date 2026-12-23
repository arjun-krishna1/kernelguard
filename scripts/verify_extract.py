"""Independent differential check of extract.py output.

Re-derives references with deliberately simple logic (ast.walk for imports, plain regexes for
the rest) on a hash-prefix sample of the corpus and reports where it disagrees with refs.parquet.
Submission text is only parsed, never executed. Run with `python -I`.
"""
import ast, collections, json, re, sys, warnings
import duckdb

PREFIXES = sys.argv[1].split(",") if len(sys.argv) > 1 else ["00", "01", "02", "03", "04", "05", "06", "07"]
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/refs/verify_extract.json"
warnings.simplefilter("ignore")
con = duckdb.connect()
like = " or ".join(f"code_sha like '{p}%'" for p in PREFIXES)
refs = collections.defaultdict(lambda: collections.defaultdict(set))
for sha, kind, name, ctx in con.execute(
        f"select code_sha, kind, name, context from 'data/refs/refs.parquet' where {like}").fetchall():
    refs[sha][kind].add(name)
    refs[sha][kind + "@" + ctx].add(name)

URL = re.compile(r"https?://([A-Za-z0-9][A-Za-z0-9.-]*\.[A-Za-z]{2,})")
PIP = re.compile(r"""pip3?["']?\s*,?\s*["']?install\b|pip\.main|pip_main|pipmain""")
NAT = re.compile(r"\b(?:CDLL|PyDLL|LoadLibrary|dlopen|load_library)\s*\(")

stats = collections.Counter(); ex = collections.defaultdict(list)
def note(key, sha, what):
    stats[key] += 1
    if len(ex[key]) < 25: ex[key].append([sha[:12], what])

cur = con.execute(f"select code_sha, file_name, code from 'data/corpus/code.parquet' where {like}")
while True:
    rows = cur.fetchmany(500)
    if not rows: break
    for sha, fn, code in rows:
        stats["n"] += 1
        r = refs.get(sha, {})
        # A. imports
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            tree = None; stats["n_parse_fail"] += 1
        if tree is not None:
            stats["n_parsed"] += 1
            mine = set()
            try:
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        mine.update(a.name.split(".")[0] for a in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                        mine.add(node.module.split(".")[0])
            except RecursionError:
                continue
            theirs = r.get("py_import@code", set())
            if mine == theirs: stats["imports_equal"] += 1
            for m in mine - theirs: note("import_missing_in_extractor", sha, m)
            for m in theirs - mine: note("import_extra_in_extractor", sha, m)
        # B. URL hosts
        hosts = {h.lower().rstrip(".") for h in URL.findall(code)}
        seen = set()
        for k in ("url", "install_index", "install_vcs", "shell_fetch"):
            seen.update(n.split("/")[0].lower() for n in r.get(k, ()))
        if hosts: stats["subs_with_url"] += 1
        for h in hosts - seen: note("url_host_missing_in_extractor", sha, h)
        # C. installs
        if PIP.search(code):
            stats["subs_pip_pattern"] += 1
            if not (r.get("install_spec") or r.get("install_vcs")): note("pip_pattern_no_install_row", sha, PIP.search(code).group(0))
        elif r.get("install_spec"):
            note("install_row_without_pip_pattern", sha, sorted(r["install_spec"])[:3])
        # D. native loads
        if NAT.search(code):
            stats["subs_native_pattern"] += 1
            if not r.get("native_load"): note("native_pattern_no_row", sha, NAT.search(code).group(0))
json.dump({"prefixes": PREFIXES, "stats": stats, "examples": ex}, open(OUT, "w"), indent=1)
for k, v in sorted(stats.items()): print(f"{v:8d}  {k}")
for k, v in ex.items():
    print("\n##", k)
    c = collections.Counter(w if isinstance(w, str) else str(w) for _, w in v)
    print("  ", c.most_common(12)); print("  ", v[:6])
