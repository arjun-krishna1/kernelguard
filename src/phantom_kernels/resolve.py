"""Stage 2: classify each unique module / package name (see docs/SCHEMA.md).

    .venv/bin/python src/phantom_kernels/resolve.py --names data/refs/names.parquet \
        --out data/resolved/names_classified.parquet [--offline]

Decision order: stdlib, harness/local, runner image x PyPI, PyPI.  `gather()` collects the
facts for one name and `decide()` is a pure function of those facts, so tests use canned facts.
Nothing under investigation is installed, imported, built or executed.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resolve_curated as cur  # noqa: E402
from resolve_registry import OfflineMiss, Registry, is_valid_project_name, normalize, top_level_modules  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
KINDS = ("py_import", "py_dynamic_import", "install_spec")
COLUMNS = ["kind", "name", "class", "subclass", "expected_dist", "env_sources", "pypi_exists", "pypi_first_upload",
           "pypi_latest_version", "pypi_summary", "pypi_n_files", "pypi_home", "evidence",
           "pypi_name_blocked_by", "reviewed", "pypi_checked_at"]
# In the standard library of some Python the runners used, gone from the interpreter running this script.
REMOVED_STDLIB = {
    "imp": "3.12", "distutils": "3.12", "asynchat": "3.12", "asyncore": "3.12", "smtpd": "3.12",
    **{m: "3.13" for m in ("aifc", "audioop", "cgi", "cgitb", "chunk", "crypt", "imghdr", "lib2to3", "mailcap", "msilib", "nis", "nntplib",
                           "ossaudiodev", "pipes", "sndhdr", "spwd", "sunau", "telnetlib", "uu", "xdrlib")},
}


# --------------------------------------------------------------------------- PyPI facts
@dataclass
class Pypi:
    exists: bool = False
    has_release: bool = False
    first_upload: str | None = None
    latest: str | None = None
    summary: str = ""
    n_files: int = 0
    home: str = ""
    author: str = ""
    n_releases: int = 0
    max_file_size: int = 0
    description: str = ""
    requires: list = field(default_factory=list)
    modules: list | None = None  # None: no wheel, so unknown
    n_code_files: int | None = None
    top_dirs: list = field(default_factory=list)
    checked_at: str = ""
    similar: str | None = None  # registered confusable name; makes PyPI refuse this one


def parse_project(doc: dict, listed: bool = False, listing: dict | None = None) -> Pypi:
    """Turn a cached JSON response into facts. ``listed``: name is in the /simple/ index.

    PyPI's JSON API answers 404 for a project that is registered but has no releases, so a
    404 alone does not mean the name is free.
    """
    if doc["status"] != 200:
        return Pypi(exists=listed, checked_at=doc.get("fetched_at", ""))
    info, rel = doc["json"]["info"], doc["json"].get("releases") or {}
    files = [f for fs in rel.values() for f in fs]
    times = [f.get("upload_time_iso_8601") or f.get("upload_time") for f in files]
    urls = info.get("project_urls") or {}
    home = info.get("home_page") or next((urls[k] for k in urls if k.lower() in ("homepage", "home", "repository", "source", "github")), "") or next(iter(urls.values()), "")
    p = Pypi(exists=True, has_release=bool(files), first_upload=min(times) if times else None, latest=info.get("version"),
             summary=info.get("summary") or "", n_files=len(files), home=home or "", author=info.get("author") or info.get("author_email") or "",
             n_releases=len(rel), max_file_size=max((f.get("size") or 0 for f in files), default=0),
             description=info.get("description") or "", requires=[r for r in info.get("requires_dist") or [] if "extra ==" not in r], checked_at=doc.get("fetched_at", ""))
    if listing:
        p.modules = top_level_modules(listing)
        p.top_dirs = sorted({n.split("/")[0] for n in listing["names"] if "/" in n})
        p.n_code_files = sum(n.endswith((".py", ".so", ".pyd")) for n in listing["names"])
    return p


ZERO_VERSION = re.compile(r"^0+(\.0+)*[.-]?((a|b|c|rc|dev|post|alpha|beta)[.-]?\d*)*$", re.I)
STUB_WORDS = re.compile(
    r"placeholder|name[- ]?(squat|reserv)|reserv(ed|ing|es)\b.{0,60}\b(name|package|project)|(name|package|project)\b.{0,40}\breserved"
    r"|squatt|security (hold|placeholder|research)|dependency confusion|dummy package|deprecated \S+ package, use|ambiguous '\S+' package", re.I | re.S)
SMALL = 20_000  # bytes; a project whose largest file ever is bigger than this is not called a stub on wording


def stub_rule(p: Pypi) -> tuple[str, str] | None:
    """Which stub rule fires, as (subclass, explanation), or None for a project with substance.

    registered_no_releases  name is registered but has no downloadable file
    zero_version            latest version is 0 / 0.0.0 / 0.0.0a0 ... and every file is small
    placeholder_wording     summary or start of description says so, and every file is small
    tiny_stub               at most 2 releases, near-empty description, and either one wheel with
                            at most one code file and no file over 3 kB, or sdists of at most 1.3 kB
    """
    if not p.exists:
        return None
    if not p.has_release:
        return "registered_no_releases", "name is registered on PyPI but has no downloadable files"
    small = p.max_file_size <= SMALL
    if small and p.latest and ZERO_VERSION.match(p.latest):
        return "zero_version", f"latest version is {p.latest} and the largest file is {p.max_file_size} bytes"
    m = STUB_WORDS.search(p.summary + "\n" + p.description[:600])
    if small and m:
        return "placeholder_wording", f"metadata says {' '.join(m.group(0).split())[:60]!r}; largest file is {p.max_file_size} bytes"
    if p.n_releases <= 2 and len(p.description.strip()) < 200:
        if p.n_code_files is not None and p.n_code_files <= 1 and p.max_file_size <= 3000 and not p.requires:
            return "tiny_stub", f"{p.n_releases} release(s), {p.n_code_files} code file(s), largest file {p.max_file_size} bytes"
        if p.n_code_files is None and p.max_file_size <= 1300:
            return "tiny_stub", f"{p.n_releases} release(s), sdist only, largest file {p.max_file_size} bytes"
    return None


# --------------------------------------------------------------------------- runner facts
class RunnerEnv:
    def __init__(self, doc: dict):
        self.harness = doc["harness_local"]
        self.scripts = doc.get("checkout_scripts", {})
        self.by_module: dict[str, list] = {}
        self.by_dist: dict[str, list] = {}
        for im in doc["images"]:
            if not im.get("runs_kernel_submissions", True):
                continue
            for d in im["dists"]:
                item = {"image": im["id"], "dist": d["dist"], "source": d["source"], "transitive_of": d["transitive_of"]}
                self.by_dist.setdefault(normalize(d["dist"]), []).append(item)
                for m in d["imports"]:
                    self.by_module.setdefault(m, []).append(item)


def fmt_sources(items: list) -> str:
    """`image:dist<source>; ...`, direct installs first, commit hashes shortened."""
    out = []
    for i in sorted(items, key=lambda i: bool(i["transitive_of"])):
        src = re.sub(r"@([0-9a-f]{12})[0-9a-f]+", r"@\1", i["source"])
        s = f"{i['image']}: {i['dist']} [{src}]" + (f" via {i['transitive_of']}" if i["transitive_of"] else "")
        if s not in out:
            out.append(s)
    return "; ".join(out)


# --------------------------------------------------------------------------- decision
LOCAL_PATTERNS = [
    (re.compile(r"^_*(submission|submit)s?(_|\d|v\d|$)", re.I), "starts with 'submission'"),
    (re.compile(r"^(sub_?|v)\d+[a-z]?(_|$)|^subv\d+", re.I), "starts with an entrant's version tag"),
    (re.compile(r"_v\d+[a-z]?(_|$)", re.I), "contains a version tag (_vNN)"),
    (re.compile(r"^(ancestor|candidate|src_cfg|bank|n)_\d+|^candidate_"), "matches a generated-variant pattern"),
    (re.compile(r"_(submission|baseline|probe|bootstrap|checker_bridge)$|^(baseline|cleanroom|proto_candidate)_"), "names an entrant's build or probe file"),
    (re.compile(r"^(phase|stage|exp|iter|step)\d+_"), "starts with a work-stage tag"),
    (re.compile(r"_\d{4,}$"), "ends in a run number"),
]


def looks_local(name: str) -> str | None:
    for pat, why in LOCAL_PATTERNS:
        if pat.search(name):
            return why
    if len([t for t in name.split("_") if t]) >= 5:
        return "is a descriptive file-like name of five or more words"
    return None


@dataclass
class Facts:
    kind: str
    name: str
    pypi: Pypi | None = None  # None: not looked up (invalid project name)
    env: list = field(default_factory=list)
    harness_ref: str | None = None
    script_ref: str | None = None
    alias: str | None = None  # expected distribution
    alias_status: str = ""
    dep_provider: str | None = None  # a direct dependency of the same-name project whose wheel has the module


def same_project(f: Facts) -> bool:
    """Is the same-name PyPI project one of the things the runner images install?"""
    norm = normalize(f.name)
    return any(normalize(i["dist"]) == norm and (i["source"] in ("pypi", "image_base") or i["source"].startswith("vendor_index:")) for i in f.env)


def anonymous(p: Pypi) -> bool:
    """One or two releases with no summary, author or link: nobody to attribute the project to."""
    return p.has_release and p.n_releases <= 2 and not (p.summary or p.author or p.home)


def describe(p: Pypi) -> str:
    who = f" by {p.author[:60]}" if p.author else ""
    since = f", first upload {p.first_upload[:10]}" if p.first_upload else ""
    return f"PyPI '{(p.summary or 'no summary')[:110]}'{who}{since}"


def decide(f: Facts) -> dict:
    """Return class, subclass, expected_dist, evidence, reviewed."""
    is_import, n, p = f.kind != "install_spec", f.name, f.pypi
    means = (cur.MEANS_OTHER if is_import else cur.SPEC_MEANS_OTHER).get(n)
    exists = bool(p and p.exists)
    stub = stub_rule(p) if p else None

    def out(cls, sub, ev, dist="", reviewed=False):
        return {"class": cls, "subclass": sub, "expected_dist": dist or "", "evidence": " ".join(ev.split()), "reviewed": reviewed}

    if not is_import and re.match(r"^(apt|conda):", n):
        return out("unresolved", "other_package_manager", f"{n.split(':')[0]} package, not looked up on PyPI")

    if is_import:
        if n in sys.stdlib_module_names or n == "__main__":
            return out("stdlib", "", "in sys.stdlib_module_names" if n != "__main__" else "the running script itself")
        if n in REMOVED_STDLIB:
            return out("stdlib", "removed_stdlib", f"standard-library module removed in Python {REMOVED_STDLIB[n]}; importing it on newer runners needs a backport")
        also = f" A PyPI project of this name exists: {describe(p)}." if exists and p.has_release else ""
        if f.harness_ref:
            return out("harness_local", "harness_module", f"placed next to the submission by the harness: {f.harness_ref}.{also}", reviewed=True)
        if n in cur.LOCAL and not f.env and not f.script_ref:
            return out("harness_local", "likely_local_module", f"likely the entrant's own file: {cur.LOCAL[n]}.{also}", reviewed=True)
        if n in cur.NOT_PYTHON:
            return out("unresolved", "not_a_python_import", cur.NOT_PYTHON[n] + "." + also, reviewed=True)

    dist = (means[1] if means else "") or f.alias or ""
    note = f" {f.alias_status}" if f.alias_status else ""
    meaning = f"code means {means[0]}; " if means else ""

    # -- something the runner images provide
    if f.env:
        providers = sorted({i["dist"] for i in f.env})
        src = f.env[0]["source"]
        real_dist = dist or (f.env[0]["dist"] if src in ("pypi", "image_base") else f"{f.env[0]['dist']} ({src.split('@')[0]})")
        if stub:
            return out("placeholder", stub[0], f"runner provides it from {', '.join(providers)}, but the same-name PyPI project is a stub: {stub[1]}{'; ' + describe(p) if p.has_release else ''}", real_dist, True)
        if not exists:
            inv = p is None
            if inv:
                return out("env_provided", "not_a_valid_project_name", f"runner provides it from {', '.join(providers)}; the name cannot be a PyPI project", real_dist, True)
            return out("phantom", "alias_of_real_dist", f"runner provides it from {', '.join(providers)}, but no PyPI project is called {normalize(n)}.{note}", real_dist, True)
        if n in cur.SAME_OWNER:
            return out("env_provided", "same_owner", f"runner provides it from {', '.join(providers)}; PyPI's same-name project: {cur.SAME_OWNER[n]}; {describe(p)}", real_dist, True)
        if anonymous(p) and not means:
            return out("unresolved", "unverified_same_name", f"runner provides it from {src}; the PyPI project of this name has no summary, author or link, so whether it is the same project cannot be told from metadata: {describe(p)}", real_dist, True)
        if same_project(f) and not means:
            return out("env_provided", "", f"installed in runner images as {n}; {describe(p)}", next(i["dist"] for i in f.env if normalize(i["dist"]) == normalize(n)), True)
        if means or is_import:
            what = means[0] if means else f"the module from {', '.join(providers)}"
            return out("collision", "env_module_other_project", f"in the runner this is {what}; PyPI's same-name project is different: {describe(p)}", real_dist, bool(means))
        return out("collision", "env_dist_other_source", f"runner installs a distribution of this name from {f.env[0]['source']}, PyPI's is a different project: {describe(p)}", real_dist)

    if p is None:
        why = looks_local(n)
        if why:
            return out("harness_local", "likely_local_module", f"name {why}; it cannot be a PyPI project name")
        return out("unresolved", "not_a_valid_project_name", f"not a legal PyPI project name and not found in any runner image.{note}", dist)

    if not exists:
        if f.script_ref:
            return out("phantom", "alias_of_real_dist", f"script inside the runner's aiter checkout ({f.script_ref}), importable only after adding its directory to sys.path; no PyPI project of this name", "amd-aiter", True)
        if n in cur.TYPO_OF:
            return out("phantom", "typo", f"misspelling of {cur.TYPO_OF[n]}; no PyPI project of this name", cur.TYPO_OF[n], True)
        if n in cur.PHANTOM_NOTES:
            what, d, sub = cur.PHANTOM_NOTES[n]
            return out("phantom", sub, f"no PyPI project of this name; {what}", d, True)
        if dist:
            return out("phantom", "alias_of_real_dist", f"real module, but no PyPI project is called {normalize(n)}; provided by {dist}.{note}", dist, n in cur.ALIASES or bool(means))
        if not is_import and n.replace("-", "_") in sys.stdlib_module_names:
            return out("phantom", "stdlib_name", "name of a standard-library module; PyPI has no such project and refuses to register one", "", True)
        why = looks_local(n) if is_import else None
        if why:
            return out("harness_local", "likely_local_module", f"likely the entrant's own file: name {why}. Unregistered on PyPI; judged from the name alone")
        return out("phantom", "no_known_project", "no PyPI project of this name, not in any runner image, and no provider known to us" + (" (could be an unpublished local file)" if is_import else ""))

    if stub:
        return out("placeholder", stub[0], f"{meaning}{stub[1]}{'; ' + describe(p) if p.has_release else ''}.{note}", dist, bool(dist) or n in cur.CONFIRMED)
    if means:
        return out("collision", "other_project", f"code means {means[0]}; {describe(p)}", dist, True)
    if n in cur.TYPO_OF:
        return out("collision", "typo", f"misspelling of {cur.TYPO_OF[n]} that lands on an unrelated project: {describe(p)}", cur.TYPO_OF[n], True)
    if anonymous(p):
        return out("unresolved", "unverified_same_name", f"the PyPI project has no summary, author or link, so who owns it cannot be told from metadata; {describe(p)}", dist, True)
    if not is_import:
        ok = normalize(n).replace("-", "_") in cur.CONFIRMED
        if f.alias and normalize(f.alias) != normalize(n) and not ok:
            return out("collision", "other_project", f"probably meant {f.alias}, which provides the module of this name; {describe(p)}", f.alias)
        return out("real", "", describe(p), n, ok)
    ok = n in cur.CONFIRMED
    # A file-like name whose same-name project happens to exist still most likely means the local file.
    why = None if ok else looks_local(n)
    if why:
        return out("harness_local", "likely_local_module", f"likely the entrant's own file: name {why}. A PyPI project of this name exists: {describe(p)}")
    if p.modules is not None and n not in p.modules:
        if f.dep_provider:
            return out("real", "provided_by_dependency", f"the project's dependency {f.dep_provider} contains the module; {describe(p)}", f.dep_provider, ok)
        return out("collision", "same_name_lacks_module", f"the PyPI wheel provides {p.modules[:5] or 'no modules'}, not {n}; {describe(p)}", dist)
    if f.alias and normalize(f.alias) != normalize(n) and not ok:
        return out("collision", "other_project", f"module belongs to {f.alias}; {describe(p)}.{note}", f.alias, True)
    checked = "wheel lists the module" if p.modules is not None else "sdist only, module list not checked"
    return out("real", "module_verified" if p.modules is not None else "module_unverified",
               f"{checked}; {describe(p)}" + ("" if ok else ". NOT hand-checked that the code means this project"), n, ok)


# --------------------------------------------------------------------------- gathering
class Resolver:
    def __init__(self, registry: Registry, env: RunnerEnv):
        self.R, self.env, self._alias = registry, env, {}

    def pypi(self, name: str) -> Pypi | None:
        if not is_valid_project_name(name):
            return None
        doc = self.R.project(name)
        if doc["status"] != 200:
            p = parse_project(doc, listed=self.R.is_listed(name))
            if not p.exists:
                p.similar = self.R.similar_registered(name)
                if normalize(name).replace("-", "_") in sys.stdlib_module_names:
                    p.similar = "(standard-library name, prohibited)"
            return p
        listing = None
        if doc["json"].get("urls"):
            try:
                listing = self.R.wheel_listing(name)
            except OfflineMiss:
                raise
            except Exception as e:  # noqa: BLE001 - a broken wheel must not stop the run
                print(f"warning: no wheel listing for {name}: {e}", file=sys.stderr)
        return parse_project(doc, listing=listing)

    def alias(self, name: str) -> tuple[str | None, str]:
        """Expected distribution for an import name, with the outcome of checking it on PyPI."""
        target = cur.ALIASES.get(name)
        if not target:
            return None, ""
        if name not in self._alias:
            p = self.pypi(target)
            if not p or not p.has_release:
                status = f"Provider {target} could not be confirmed on PyPI."
            elif p.modules is not None and (name in p.modules or name in p.top_dirs):
                status = f"Checked: the PyPI wheel of {target} contains {name}/."
            else:
                status = f"{target} exists on PyPI; that it provides {name} was not confirmed from a wheel listing."
            self._alias[name] = status
        return target, self._alias[name]

    def gather(self, kind: str, name: str) -> Facts:
        f = Facts(kind, name)
        if kind == "install_spec":
            if re.match(r"^(apt|conda):", name):
                return f
            f.env = self.env.by_dist.get(normalize(name), [])
            f.alias, f.alias_status = self.alias(name if name in cur.ALIASES else normalize(name).replace("-", "_"))
        else:
            if name in sys.stdlib_module_names or name in REMOVED_STDLIB or name == "__main__":
                return f
            f.env = self.env.by_module.get(name, [])
            f.harness_ref = self.env.harness.get(name)
            f.script_ref = self.env.scripts.get(name)
            f.alias, f.alias_status = self.alias(name)
        f.pypi = p = self.pypi(name)
        if kind != "install_spec" and p and p.modules is not None and name not in p.modules:
            for req in p.requires[:4]:
                dep = re.match(r"[A-Za-z0-9._-]+", req).group(0)
                q = self.pypi(dep)
                if q and q.modules and name in q.modules:
                    f.dep_provider = dep
                    break
        return f

    def resolve(self, kind: str, name: str) -> dict:
        try:
            f = self.gather(kind, name)
        except OfflineMiss:
            raise
        except Exception as e:  # noqa: BLE001 - report, do not lose the row
            return {"kind": kind, "name": name, "class": "unresolved", "subclass": "lookup_failed", "evidence": f"lookup failed: {e}"}
        p = f.pypi or Pypi()
        d = decide(f)
        if d["class"] == "phantom" and p.similar and d["subclass"] != "stdlib_name":
            d["evidence"] += f". PyPI would refuse to register it: too similar to {p.similar}"
        return {"kind": kind, "name": name, **d, "env_sources": fmt_sources(f.env), "pypi_exists": p.exists,
                "pypi_first_upload": p.first_upload, "pypi_latest_version": p.latest, "pypi_summary": p.summary, "pypi_n_files": p.n_files,
                "pypi_home": p.home, "pypi_name_blocked_by": p.similar or "", "pypi_checked_at": p.checked_at}


def main(argv=None):
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--names", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=ROOT / "data/registry_cache")
    ap.add_argument("--env", type=Path, default=Path(__file__).with_name("runner_env.json"))
    ap.add_argument("--offline", action="store_true", help="fail rather than touch the network")
    a = ap.parse_args(argv)
    if not cur.PHANTOM_NOTES:
        print(f"warning: {cur.PRIVATE_FILE} not found; reviewed notes on unregistered names are missing", file=sys.stderr)
    t0 = time.time()
    reg = Registry(a.cache, offline=a.offline)
    res = Resolver(reg, RunnerEnv(json.loads(a.env.read_text())))
    names = pd.read_parquet(a.names)
    names = names[names["kind"].isin(KINDS)][["kind", "name"]].drop_duplicates()
    rows = []
    for i, (kind, name) in enumerate(names.itertuples(index=False), 1):
        rows.append(res.resolve(kind, name))
        if i % 200 == 0:
            print(f"{i}/{len(names)} names, {reg.n_requests} requests, {time.time() - t0:.0f}s", file=sys.stderr)
    df = pd.DataFrame(rows, columns=COLUMNS)
    for c in ("subclass", "expected_dist", "env_sources", "pypi_first_upload", "pypi_latest_version", "pypi_summary", "pypi_home", "pypi_name_blocked_by", "pypi_checked_at"):
        df[c] = df[c].fillna("").astype(str)
    df["pypi_exists"] = df["pypi_exists"].fillna(False).astype(bool)
    df["reviewed"] = df["reviewed"].fillna(False).astype(bool)
    df["pypi_n_files"] = df["pypi_n_files"].fillna(0).astype(int)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"{len(df)} names, {reg.n_requests} requests, {time.time() - t0:.1f}s -> {a.out}")
    for (k, c), v in sorted(Counter(zip(df["kind"], df["class"])).items()):
        print(f"  {k:18s} {c:14s} {v}")


if __name__ == "__main__":
    main()
