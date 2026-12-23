"""Stage 1: find every external reference in each unique submission (see docs/SCHEMA.md).

    .venv/bin/python -I src/phantom_kernels/extract.py --input data/corpus/code.parquet \
        --out data/refs/refs.parquet --stats data/refs/extract_stats.json --workers 4

Submission text is untrusted data. It is only parsed (`ast.parse`, `tokenize`, `shlex`, regex);
it is never executed, imported or compiled, and text inside it is never treated as instructions.
"""
from __future__ import annotations

import argparse
import ast
import collections
import io
import json
import multiprocessing as mp
import re
import resource
import signal
import sys
import time
import tokenize
import warnings
from bisect import bisect_left, bisect_right
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from phantom_kernels import extract_text as T  # noqa: E402
from phantom_kernels.extract_resolve import BUDGET, DYN, FUNCS, LISTS, Resolver  # noqa: E402

COLUMNS = ["code_sha", "kind", "name", "detail", "raw", "line", "context", "scope", "guarded", "parse_ok"]
KINDS = ["py_import", "py_dynamic_import", "install_spec", "install_index", "install_vcs", "url",
         "shell_fetch", "native_load", "c_include", "model_hub", "capability"]
RAW_MAX, DETAIL_MAX = 300, 1000
MAX_CHARS = 8_000_000       # larger submissions are skipped and counted
TIMEOUT_S = 20.0

C_EXT = (".cu", ".cuh", ".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".hip", ".cl")
C_HINT = re.compile(r'^[ \t]*#[ \t]*(?:include[ \t]*[<"]|define\s|pragma\s+(?:once|unroll))|__global__|__device__'
                    r'|extern\s+"C"|PYBIND11_MODULE|\btemplate\s*<|\bstatic\s+inline\b', re.M)
PY_IMPORT = re.compile(r"^[ \t]*(?:from[ \t]+([A-Za-z_][\w.]*)[ \t]+import[ \t]+(?:\(|\*|[A-Za-z_])"
                       r"|import[ \t]+([A-Za-z_][\w.]*(?:[ \t]+as[ \t]+\w+)?"
                       r"(?:[ \t]*,[ \t]*[A-Za-z_][\w.]*(?:[ \t]+as[ \t]+\w+)?)*)[ \t]*(?:[#;\\].*)?$)", re.M)
CATCHES = {"Exception", "BaseException", "ImportError", "ModuleNotFoundError"}

# Cheap substring prefilter. Only AST nodes whose lines contain one of these are visited, so
# every pattern handled below must contain at least one of them.
TEXT_LITS = ("install", "://", "git@", "wget", "curl", "clone", "aria2c", "dlopen", "DLL", "LoadLibrary",
             "load_library", "-l", "include", "hub", "from_pretrained", "snapshot_download", "uv")
CODE_LITS = TEXT_LITS + ("subprocess", "system(", "popen", "Popen", "socket", "urllib", "requests", "httpx",
                         "exec(", "eval(", "compile(", "pickle", "load(", "__import__", "import_module",
                         "open(", "write_text", "write_bytes", "NamedTemporaryFile", "mkstemp", "copy",
                         "move(", "urlretrieve")
COMMENT_LITS = ("install", "://", "git@", "wget", "curl", "clone", "aria2c", "dlopen", "DLL", "LoadLibrary",
                "load_library", '"-l', "'-l", "hub.load", "hf_hub", "from_pretrained", "snapshot_download", "uv add")
STR_OR_COMMENT = re.compile(
    r"""(?P<s>[rbfuRBFU]{0,2}(?:\"\"\"(?:[^\\]|\\.)*?\"\"\"|'''(?:[^\\]|\\.)*?'''"""
    r"""|"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'))|(?P<c>\#[^\n]*)""", re.S)
CAP_RX = [
    ("subprocess", r"\b(?:subprocess|_?sp)\.(?:run|Popen|call|check_\w+|getoutput|getstatusoutput)\s*\("),
    ("os.system", r"\bos\.system\s*\("), ("os.popen", r"\bos\.popen\s*\("),
    ("socket", r"\bsocket\.\w+\s*\("), ("urllib", r"\burllib\.request\.\w+\s*\(|\burlopen\s*\("),
    ("requests", r"\brequests\.(?:get|post|put|request|Session|head)\s*\("), ("httpx", r"\bhttpx\.\w+\s*\("),
    ("exec", r"(?<![\w.])exec\s*\(\s*(?![\"'])\w"), ("eval", r"(?<![\w.])eval\s*\(\s*(?![\"'])\w"),
    ("compile", r"(?<![\w.])compile\s*\(\s*(?![\"'])\w"),
    ("pickle.load", r"\bpickle\.loads?\s*\("), ("torch.load", r"\btorch\.load\s*\("),
    ("write_outside_cwd", r"\bopen\s*\(\s*f?[\"'](?:/(?!dev/)|~)[^\"'\n]*[\"']\s*,\s*[\"'][wax]"),
]
CAP_RX = [(t, re.compile(r)) for t, r in CAP_RX]


class SubmissionTimeout(BaseException):
    """BaseException so that no `except Exception` below can swallow it."""


class Lines:
    """Line lookups over the submission text."""

    def __init__(self, code: str):
        self.code = code
        self.lines = code.split("\n")
        self._starts = None

    @property
    def starts(self):
        if self._starts is None:
            s, pos = [], 0
            for ln in self.lines:
                s.append(pos)
                pos += len(ln) + 1
            self._starts = s
        return self._starts

    def line_of(self, off: int) -> int:
        return bisect_right(self.starts, off)

    def raw(self, line: int, needle: str = "", end: int | None = None) -> str:
        if end and end > line:
            s = " ".join(x.strip()[:RAW_MAX] for x in self.lines[line - 1:min(end, line + 25)])
        else:
            s = self.lines[line - 1].strip() if 0 < line <= len(self.lines) else ""
        if len(s) > RAW_MAX and needle:
            k = s.find(needle[:40])
            if k > 100:
                s = s[k - 100:]
        return s[:RAW_MAX]

    def hot(self, literals) -> list[int]:
        """Sorted line numbers containing any of the literals."""
        code, st, out = self.code, self.starts, set()
        for lit in literals:
            p = code.find(lit)
            while p >= 0:
                ln = bisect_right(st, p)
                out.add(ln)
                if ln >= len(st):
                    break
                p = code.find(lit, st[ln])
        return sorted(out)


class Extractor:
    def __init__(self, code: str, file_name: str | None):
        self.file_name = (file_name or "").lower()
        self.L = Lines(code)
        self.code = code
        self.rows: list[dict] = []
        self.caps: dict[str, tuple[int, str]] = {}
        self.consumed: list[tuple[int, int, str]] = []
        self.parse_ok = False

    # ---------------------------------------------------------------- output
    def add(self, kind, name, detail, line, context, scope="", guarded=False, end=None, needle=""):
        self.rows.append({"kind": kind, "name": (name or "")[:RAW_MAX], "detail": detail[:DETAIL_MAX],
                          "raw": self.L.raw(line, needle or detail, end), "line": line, "context": context,
                          "scope": scope, "guarded": guarded})

    def cap(self, token, line):
        if token not in self.caps or line < self.caps[token][0]:
            self.caps[token] = (line, self.L.raw(line, token))

    def finish(self) -> list[dict]:
        for tok, (line, raw) in self.caps.items():
            self.rows.append({"kind": "capability", "name": tok, "detail": tok, "raw": raw, "line": line,
                              "context": "c_source" if self.is_c else "code", "scope": "", "guarded": False})
        seen, out = set(), []
        for r in sorted(self.rows, key=lambda r: (r["line"], r["kind"], r["name"], r["detail"], r["context"])):
            key = (r["kind"], r["name"], r["detail"], r["line"], r["context"])
            if key in seen:
                continue
            if r["kind"] == "url" and any(lo <= r["line"] <= hi and r["detail"] in u for lo, hi, u in self.consumed):
                continue
            seen.add(key)
            r["parse_ok"] = self.parse_ok
            out.append(r)
        return out

    # ---------------------------------------------------------------- text scanning
    def scan_text(self, text, where, context, natural, shell_ctx=None, includes=True, argv=True):
        """All text-level kinds. `where(offset, needle)` maps an offset to a line number."""
        spans = []
        for s, e, kind, name, detail in T.scan_shell(text, natural):
            ln = where(s, text[s:s + 12].split("\n")[0])
            self.add(kind, name, detail, ln, shell_ctx or context, needle=text[s:s + 12])
            spans.append((s, e))
        if argv and ("install" in text or "wget" in text or "curl" in text or "clone" in text):
            for s, e, kind, name, detail in T.scan_text_argv(text):
                ln = where(s, text[s:s + 6])
                self.add(kind, name, detail, ln, context, needle=text[s:s + 6])
                spans.append((s, e))
        for off, url in T.find_urls(text):
            if any(s <= off < e for s, e in spans):
                continue
            host = T.split_url(url)[0]
            self.add("url", host if host != DYN else T.DYNAMIC_NAME, url, where(off, url[:30]), context, needle=url)
        native = "dlopen" in text or "DLL" in text or "oad" in text and ("LoadL" in text or "load_l" in text)
        for m in T.DLOPEN_RE.finditer(text) if native else ():
            self.add("native_load", T.lib_name(m.group(2)), m.group(2), where(m.start(), m.group(2)), context,
                     needle=m.group(0))
        for m in T.MODEL_RE.finditer(text) if "hub" in text or "snapshot" in text or "pretrained" in text else ():
            self.add("model_hub", m.group(3), f"{m.group('fn')}({m.group(3)})", where(m.start(), m.group(3)), context)
        if includes and "include" in text:
            for m in T.INCLUDE_RE.finditer(text):
                h = (m.group(1) or m.group(2)).strip()
                self.add("c_include", h, m.group(0).strip(), where(m.start(1) if m.group(1) else m.start(2), h),
                         context, needle=h)

    def quoted_lflags(self, text, where, context):
        if "-l" in text:
            for m in re.finditer(r"""["'](-l[^"'\n]{1,200})["']""", text):
                for off, lib, flag in T.linker_libs(m.group(1)):
                    self.add("native_load", lib, flag, where(m.start(), m.group(1)), context)

    # ---------------------------------------------------------------- entry
    def run(self) -> list[dict]:
        self.is_c = False
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tree = ast.parse(self.code)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            tree = None
        if tree is not None:
            self.parse_ok = True
            self.run_ast(tree)
        else:
            # decided by content: Python submissions are sometimes uploaded with a .cpp/.cu name
            self.is_c = not PY_IMPORT.search(self.code) and (
                self.file_name.endswith(C_EXT) or bool(T.INCLUDE_RE.search(self.code)))
            self.run_c() if self.is_c else self.run_fallback()
        return self.finish()

    def run_c(self):
        def where(off, needle=""):
            return self.L.line_of(off)
        self.scan_text(self.code, where, "c_source", natural=True)

    # ---------------------------------------------------------------- AST path
    def run_ast(self, tree):
        aliases: dict[str, str] = {}
        self.dynamic_imports = []
        self.docs = set()
        hot = self.L.hot(("import",))
        self.walk_imports(tree, hot, aliases)
        self.R = R = Resolver(tree, aliases)
        for node, arg, scope, guarded, nm in self.dynamic_imports:
            # constants, folded constants ("tri" + "ton", chr(116) + "riton") and resolvable names
            R.budget = BUDGET
            fid = 0 if isinstance(arg, ast.Constant) else R.fid_of(node)
            for v in R.values(arg, fid):
                top = v.split(".")[0]
                if re.fullmatch(r"[A-Za-z_]\w*", top) and (top != "None") and re.fullmatch(r"[\w.{}]+", v):
                    self.add("py_dynamic_import", top, v, node.lineno, "code", scope, guarded, needle=nm)
        lits = list(CODE_LITS)
        for name, real in aliases.items():
            root = real.split(".")[0]
            if name != root and root in ("subprocess", "socket", "urllib", "requests", "httpx", "pickle", "_pickle",
                                         "cPickle", "ctypes", "pip", "asyncio"):
                lits.append(name)
            elif real in ("os.system", "os.popen", "torch.load", "torch.hub.load", "importlib.import_module"):
                lits.append(name + "(")
        self.walk_refs(tree, self.L.hot(lits), R)
        if "#" in self.code:
            self.scan_comments()

    @staticmethod
    def touches(node, hot) -> bool:
        lo = getattr(node, "lineno", None)
        if lo is None:
            return True
        for d in getattr(node, "decorator_list", ()):
            lo = min(lo, d.lineno)
        k = bisect_left(hot, lo)
        return k < len(hot) and hot[k] <= (node.end_lineno or lo)

    @staticmethod
    def catches_import_error(t) -> bool:
        for h in t.handlers:
            if h.type is None:
                return True
            for x in (h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]):
                if (x.id if isinstance(x, ast.Name) else getattr(x, "attr", None)) in CATCHES:
                    return True
        return False

    def walk_imports(self, tree, hot, aliases):
        if not hot:
            return
        stack = [(tree, False, False)]
        dyn = "__import__" in self.code or "import_module" in self.code
        pending = []
        while stack:
            node, nested, guarded = stack.pop()
            scope = "nested" if nested else "module"
            if isinstance(node, ast.Import):
                for a in node.names:
                    aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
                    ln = getattr(a, "lineno", node.lineno)
                    self.add("py_import", a.name.split(".")[0], a.name, ln, "code", scope, guarded, needle="import")
                continue
            if isinstance(node, ast.ImportFrom):
                if not node.level and node.module:
                    for a in node.names:
                        aliases[a.asname or a.name] = f"{node.module}.{a.name}"
                    self.add("py_import", node.module.split(".")[0], node.module, node.lineno, "code", scope, guarded,
                             end=node.end_lineno, needle="import")
                continue
            if dyn and isinstance(node, ast.Call):
                pending.append((node, scope, guarded))
            if isinstance(node, (ast.Try, ast.TryStar)):
                g = guarded or self.catches_import_error(node)
                kids = [(c, nested, g) for c in node.body]
                kids += [(c, nested, guarded) for c in (*node.handlers, *node.orelse, *node.finalbody)]
            elif isinstance(node, (*FUNCS, ast.ClassDef)):
                # a function body runs later, outside the enclosing try; a class body runs in place
                g = guarded if isinstance(node, ast.ClassDef) else False
                kids = [(c, True, g) for c in ast.iter_child_nodes(node)]
            elif isinstance(node, ast.expr) and not dyn:
                continue
            else:
                kids = [(c, nested, guarded) for c in ast.iter_child_nodes(node)]
            stack += [k for k in kids if self.touches(k[0], hot)]
        for node, scope, guarded in pending:
            f = node.func
            nm = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            if nm in ("__import__", "import_module") or aliases.get(nm) == "importlib.import_module":
                arg = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "name"), None)
                if arg is not None:
                    self.dynamic_imports.append((node, arg, scope, guarded, nm))

    def node_where(self, node, text):
        lo, hi = node.lineno, node.end_lineno or node.lineno
        lines = self.L.lines

        def where(off, needle=""):
            guess = min(lo + text.count("\n", 0, off), hi)
            needle = needle.replace(DYN, "\0").split("\0")[0].strip()
            if not needle or needle in lines[guess - 1]:
                return guess
            best = [i for i in range(lo, min(hi, lo + 20000) + 1) if needle in lines[i - 1]]
            return min(best, key=lambda i: abs(i - guess)) if best else guess
        return where

    def on_string(self, node, text, in_exec, is_doc):
        if len(text) < 4:
            return
        where = self.node_where(node, text)
        if is_doc:
            ctx = "docstring"
        elif C_HINT.search(text):
            ctx = "embedded_c"
        else:
            ctx = "string"
        natural = not (in_exec and ctx == "string")
        self.scan_text(text, where, ctx, natural=natural, shell_ctx=None if natural else "code")
        if ctx == "string":
            for off, lib, flag in T.linker_libs(text):
                self.add("native_load", lib, flag, where(off, "-l"),
                         "code" if text.startswith("-") or in_exec else "string", needle="-l")
        else:
            self.quoted_lflags(text, where, ctx)

    def on_argv(self, node, items):
        n = len(self.rows)
        for kind, name, detail in T.scan_argv(items):
            self.add(kind, name, detail, node.lineno, "code", end=node.end_lineno, needle="install")
            if "://" in detail:
                self.consumed.append((node.lineno, node.end_lineno, detail))
        return len(self.rows) > n

    def walk_refs(self, tree, hot, R):
        if not hot:
            return
        stack = [(tree, 0, False)]
        consumed: set[int] = set()
        while stack:
            node, fid, in_exec = stack.pop()
            R.budget = BUDGET
            inner, ex = fid, in_exec
            if isinstance(node, ast.Constant):
                v = node.value
                if isinstance(v, bytes):
                    v = v.decode("latin-1")
                if isinstance(v, str):
                    self.on_string(node, v, in_exec, id(node) in self.docs)
                continue
            if isinstance(node, (ast.Module, ast.ClassDef, *FUNCS[:2])):
                b = node.body
                if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) \
                        and isinstance(b[0].value.value, str):
                    self.docs.add(id(b[0].value))
            if isinstance(node, FUNCS):
                inner = id(node)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            elif isinstance(node, ast.JoinedStr):
                texts = ["".join(p.value if isinstance(p, ast.Constant) else DYN for p in node.values)]
                if DYN in texts[0] and (T.INSTALL_RE.search(texts[0]) or T.FETCH_RE.search(texts[0])):
                    texts = R.values(node, fid)
                for t in texts:
                    self.on_string(node, t, in_exec, False)
                for p in node.values:
                    if isinstance(p, ast.FormattedValue):
                        stack.append((p.value, fid, False))
                continue
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add) and id(node) not in consumed:
                consumed.update(id(x) for x in ast.walk(node) if isinstance(x, (ast.BinOp, *LISTS)))
                left = node
                while isinstance(left, ast.BinOp):
                    left = left.left
                if isinstance(left, LISTS) or any(isinstance(x, LISTS) for x in (node.left, node.right)):
                    if not self.on_argv(node, R.argv(node, fid)):
                        for x in ast.walk(node):
                            consumed.discard(id(x))
                            if isinstance(x, ast.BinOp):
                                consumed.add(id(x))
                elif isinstance(left, (ast.Constant, ast.JoinedStr)):
                    text = R.values(node, fid)
                    if any(T.INSTALL_RE.search(t) or T.FETCH_RE.search(t) for t in text):
                        for t in text:
                            self.on_string(node, t, in_exec, False)
                        continue
            elif isinstance(node, LISTS) and id(node) not in consumed:
                self.on_list(node, fid, R)
            elif isinstance(node, ast.Assign) and isinstance(node.value, LISTS) and len(node.targets) == 1 \
                    and isinstance(node.targets[0], ast.Name):
                if self.on_list(node.value, fid, R, node.targets[0].id):
                    consumed.add(id(node.value))
            elif isinstance(node, ast.Call):
                ex = self.on_call(node, fid, R) or in_exec
            for ch in ast.iter_child_nodes(node):
                if self.touches(ch, hot):
                    stack.append((ch, inner, ex))

    CMD_WORDS = frozenset(("pip", "pip3", "uv", "conda", "mamba", "micromamba", "apt", "apt-get",
                           "wget", "curl", "aria2c", "git"))

    def on_list(self, node, fid, R, name=None):
        words = {e.value.rsplit("/", 1)[-1] for e in node.elts[:12]
                 if isinstance(e, ast.Constant) and isinstance(e.value, str)}
        if not words & self.CMD_WORDS and "install" not in words:
            return False
        items = R.argv(node, fid)
        if name:
            items = items + R.grown(name, fid)
        return self.on_argv(node, items)

    def on_call(self, node, fid, R) -> bool:
        """Calls of interest. Returns True if string arguments are shell commands."""
        c = R.canon(node.func)
        tail = c.rsplit(".", 1)[-1]
        args, ln = node.args, node.lineno
        a0 = args[0] if args else None
        kw = {k.arg: k.value for k in node.keywords if k.arg}
        root = c.split(".")[0]
        shell = False
        if root == "subprocess" or c.startswith("asyncio.create_subprocess"):
            if tail not in ("CalledProcessError", "TimeoutExpired", "STARTUPINFO", "list2cmdline"):
                self.cap("subprocess", ln)
            shell = True
        elif c in ("os.system", "os.popen"):
            self.cap(c, ln)
            shell = True
        elif c.startswith("?.") and tail == "system":
            shell = True
        elif root == "socket":
            self.cap("socket", ln)
        elif c.startswith("urllib.request") or c in ("urllib.urlopen", "urllib.urlretrieve"):
            self.cap("urllib", ln)
        elif root == "requests" and c != "requests" or c.startswith("httpx."):
            self.cap(root, ln)
        elif c.removeprefix("builtins.") in ("exec", "eval", "compile"):
            if a0 is not None and not isinstance(a0, ast.Constant):
                self.cap(tail, ln)
        elif root in ("pickle", "_pickle", "cPickle") and tail in ("load", "loads", "Unpickler"):
            self.cap("pickle.load", ln)
        elif c == "torch.load":
            self.cap("torch.load", ln)

        if tail in ("CDLL", "PyDLL", "WinDLL", "LoadLibrary", "load_library", "dlopen") or c == "ctypes.cdll":
            arg = a0 if a0 is not None else kw.get("name", kw.get("path"))
            if arg is not None and not (isinstance(arg, ast.Constant) and not isinstance(arg.value, str)):
                for v in [v for v in R.values(arg, fid) if v not in ("None", "")] or [DYN]:
                    self.add("native_load", T.lib_name(v), v, ln, "code", needle=tail)
        elif tail in ("hf_hub_download", "snapshot_download", "from_pretrained") or c.endswith("hub.load"):
            arg = a0 if a0 is not None else kw.get("repo_id", kw.get("repo_or_dir"))
            for v in R.values(arg, fid) if arg is not None else ():
                if re.fullmatch(r"[\w.-]+/[\w.:/-]+", v):
                    self.add("model_hub", v, f"{tail}({v})", ln, "code", needle=tail)

        if "pip" in c and tail in ("main", "_main", "pip_main") and a0 is not None:
            self.on_argv(node, ["pip"] + R.argv(a0, fid))
        elif any(isinstance(a, ast.Constant) and a.value == "install" for a in args):
            self.on_argv(node, [w for a in args for w in (R.argv(a.value, fid) if isinstance(a, ast.Starred)
                                                          else R.values(a, fid))])
        if self.writes_outside(node, c, tail, a0, kw, fid, R):
            self.cap("write_outside_cwd", ln)
        return shell

    @staticmethod
    def writes_outside(node, c, tail, a0, kw, fid, R) -> bool:
        target = None
        args = node.args
        if tail == "open" and c not in ("os.open", "webbrowser.open", "Image.open"):
            is_method = isinstance(node.func, ast.Attribute) and c.split(".")[0] not in ("io", "builtins", "codecs",
                                                                                         "gzip", "lzma", "bz2")
            mode = kw.get("mode", args[0] if is_method and args else args[1] if len(args) > 1 else None)
            if isinstance(mode, ast.Constant) and isinstance(mode.value, str) and re.search("[wax+]", mode.value):
                target = node.func.value if is_method else (a0 if a0 is not None else kw.get("file"))
        elif tail in ("write_text", "write_bytes") and isinstance(node.func, ast.Attribute):
            target = node.func.value
        elif c in ("shutil.copy", "shutil.copy2", "shutil.copyfile", "shutil.move", "shutil.copytree",
                   "urllib.request.urlretrieve") and len(args) > 1:
            target = args[1]
        elif c in ("tempfile.NamedTemporaryFile", "tempfile.mkstemp"):
            return True
        if target is None:
            return False
        return any(re.match(r"/(?!dev/(?:null|std|fd|tty))|~", v) for v in R.values(target, fid))

    # ---------------------------------------------------------------- comments
    def scan_comments(self):
        hot = [ln for ln in self.L.hot(COMMENT_LITS) if "#" in self.L.lines[ln - 1]]
        if not hot:
            return
        comments = []
        try:
            for t in tokenize.generate_tokens(io.StringIO(self.code).readline):
                if t.type == tokenize.COMMENT:
                    comments.append((t.start[0], t.string, not t.line[:t.start[1]].strip()))
        except (tokenize.TokenError, SyntaxError, ValueError):
            comments = [(self.L.line_of(m.start()), m.group(0), False)
                        for m in STR_OR_COMMENT.finditer(self.code) if m.group("c")]
        self.comment_blocks(comments, hot)

    def comment_blocks(self, comments, hot):
        block: list[tuple[int, str]] = []
        hot_set = set(hot)

        def flush():
            if not any(ln in hot_set for ln, _ in block):
                return
            text = "\n".join(t for _, t in block)
            nums = [ln for ln, _ in block]

            def where(off, needle=""):
                return nums[text.count("\n", 0, off)]
            self.scan_text(text, where, "comment", natural=True, includes=False)
            self.quoted_lflags(text, where, "comment")

        for ln, s, own in comments:
            body = re.sub(r"^#+[!:]?[ \t]?", "", s)
            if not (own and block and block[-1][0] == ln - 1):
                flush()
                block = []
            block.append((ln, body))
        flush()

    # ---------------------------------------------------------------- fallback for unparseable text
    def run_fallback(self):
        code, L = self.code, self.L
        masked, nocomment, comments, pos = [], [], [], 0
        for m in STR_OR_COMMENT.finditer(code):
            blank = re.sub(r"[^\n]", " ", m.group(0))
            masked += [code[pos:m.start()], blank]
            nocomment += [code[pos:m.start()], blank if m.group("c") else m.group(0)]
            pos = m.end()
            line = L.line_of(m.start())
            if m.group("c"):
                comments.append((line, m.group(0), not L.lines[line - 1][:m.start() - L.starts[line - 1]].strip()))
                continue
            body = re.sub(r"^[rbfuRBFU]{0,2}", "", m.group(0))
            q = 3 if body[:3] in ('"""', "'''") else 1
            body = body[q:-q]
            off0 = m.end() - q - len(body)
            own = not L.lines[line - 1][:m.start() - L.starts[line - 1]].strip()
            ctx = "docstring" if q == 3 and own else "embedded_c" if C_HINT.search(body) else "string"
            if q == 1:
                body = body.replace("\\n", "\n ")        # keeps length, so offsets stay valid
            before = code[max(0, m.start() - 60):m.start()]
            ex = bool(re.search(r"(?:os\.(?:system|popen)|subprocess\.\w+)\(\s*$", before))
            self.scan_text(body, lambda off, needle="", o=off0: L.line_of(o + off), ctx, natural=not ex,
                           shell_ctx="code" if ex else None, argv=ctx != "string")
            for off, lib, flag in T.linker_libs(body) if ctx == "string" else ():
                self.add("native_load", lib, flag, line, "code" if ex else "string")
        masked.append(code[pos:]); nocomment.append(code[pos:])
        masked, nocomment = "".join(masked), "".join(nocomment)

        def where(off, needle=""):
            return L.line_of(off)
        self.comment_blocks(comments, L.hot(COMMENT_LITS))
        self.scan_text(masked, where, "code", natural=True)
        for s, e, kind, name, detail in T.scan_text_argv(nocomment):
            self.add(kind, name, detail, where(s), "code")
            self.consumed.append((where(s), where(e), detail))
        for m in T.DLOPEN_RE.finditer(nocomment):
            self.add("native_load", T.lib_name(m.group(2)), m.group(2), where(m.start()), "code")
        for m in re.finditer(r"\b(?:CDLL|PyDLL|WinDLL|LoadLibrary|load_library)\(\s*(?!None|\s|\))", masked):
            if nocomment[m.end():m.end() + 1] not in ("'", '"'):
                self.add("native_load", T.DYNAMIC_NAME, DYN, where(m.start()), "code", needle=m.group(0))
        # includes inside string literals that are never closed
        have = {r["line"] for r in self.rows if r["kind"] == "c_include"}
        for m in T.INCLUDE_RE.finditer(code):
            h = (m.group(1) or m.group(2)).strip()
            if where(m.start(1) if m.group(1) else m.start(2)) not in have:
                self.add("c_include", h, m.group(0).strip(), where(m.start()), "embedded_c", needle=h)
        for m in T.MODEL_RE.finditer(nocomment):
            self.add("model_hub", m.group(3), f"{m.group('fn')}({m.group(3)})", where(m.start()), "code")
        for m in re.finditer(r"""(?:\bimport_module|__import__)\(\s*["']([A-Za-z_][\w.]*)["']""", nocomment):
            ln = where(m.start())
            self.add("py_dynamic_import", m.group(1).split(".")[0], m.group(1), ln, "code", *self.indent_scope(ln))
        for m in PY_IMPORT.finditer(masked):
            ln = where(m.start(1) if m.group(1) else m.start(2))
            mods = [m.group(1)] if m.group(1) else [re.split(r"[ \t]+as\b", x.strip())[0].strip()
                                                    for x in m.group(2).split(",")]
            for mod in mods:
                self.add("py_import", mod.split(".")[0], mod, ln, "code", *self.indent_scope(ln), needle="import")
        for tok, rx in CAP_RX:
            m = rx.search(nocomment if tok == "write_outside_cwd" else masked)
            if m:
                self.cap(tok, where(m.start()))

    def indent_scope(self, line) -> tuple[str, bool]:
        """(scope, guarded) approximated from indentation."""
        lines = self.L.lines
        ind = len(lines[line - 1]) - len(lines[line - 1].lstrip())
        guarded = False
        for i in range(line - 2, max(-1, line - 5000), -1):
            if ind == 0:
                break
            s = lines[i].strip()
            k = len(lines[i]) - len(lines[i].lstrip())
            if s and not s.startswith("#") and k < ind:
                ind = k
                if s.startswith("try:"):
                    guarded = True
                elif re.match(r"(?:async\s+def|def|class)\b", s):
                    return "nested", guarded
        return "module", guarded


def decode_text(code: str) -> tuple[str, bool]:
    """Undo Postgres bytea hex output (`\\x2321...`) and normalise newlines / BOM."""
    was_hex = False
    if code.startswith("\\x") and re.fullmatch(r"\\x(?:[0-9a-fA-F]{2})+\s*", code):
        code = bytes.fromhex(code.strip()[2:]).decode("utf-8", "replace")
        was_hex = True
    if "\r" in code:
        code = code.replace("\r\n", "\n").replace("\r", "\n")
    return code.lstrip("\ufeff"), was_hex


def extract_refs(code: str, file_name: str | None = None) -> list[dict]:
    """All references in one submission: dicts with the SCHEMA.md columns except `code_sha`."""
    return Extractor(decode_text(code)[0], file_name).run()


# ------------------------------------------------------------------------- CLI

def _alarm(signum, frame):
    raise SubmissionTimeout


def _work(task):
    """Process one parquet row group. Returns (columns, stats)."""
    import pyarrow.parquet as pq
    path, group = task
    cols = {c: [] for c in COLUMNS}
    st = collections.Counter()
    bad = []
    signal.signal(signal.SIGALRM, _alarm)
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=128, row_groups=[group], columns=["code_sha", "file_name", "code"]):
        for sha, fname, code in zip(*(batch.column(i) for i in range(3))):
            sha, fname, code = sha.as_py(), fname.as_py(), code.as_py() or ""
            st["submissions"] += 1
            if len(code) > MAX_CHARS:
                st["skipped_too_large"] += 1
                bad.append([sha, "too_large"])
                continue
            try:
                signal.setitimer(signal.ITIMER_REAL, TIMEOUT_S)
                text, was_hex = decode_text(code)
                ex = Extractor(text, fname)
                rows = ex.run()
                signal.setitimer(signal.ITIMER_REAL, 0)
            except SubmissionTimeout:
                st["timeouts"] += 1
                bad.append([sha, "timeout"])
                continue
            except Exception as e:  # one odd submission must not stop the run; it is reported
                signal.setitimer(signal.ITIMER_REAL, 0)
                st["errors"] += 1
                bad.append([sha, f"{type(e).__name__}: {e}"[:200]])
                continue
            st["hex_decoded"] += was_hex
            st["c_source"] += ex.is_c
            st["parse_failures"] += not ex.parse_ok and not ex.is_c
            for r in rows:
                cols["code_sha"].append(sha)
                for c in COLUMNS[1:]:
                    v = r[c]
                    cols[c].append(v.encode("utf-8", "replace").decode() if isinstance(v, str) else v)
    st["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    return cols, st, bad


def main(argv=None) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/corpus/code.parquet")
    ap.add_argument("--out", default="data/refs/refs.parquet")
    ap.add_argument("--stats", default="data/refs/extract_stats.json")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    schema = pa.schema([(c, pa.int32() if c == "line" else pa.bool_() if c in ("guarded", "parse_ok") else pa.string())
                        for c in COLUMNS])
    t0 = time.time()
    n_groups = pq.ParquetFile(a.input).metadata.num_row_groups
    total, rows, bad, rss = collections.Counter(), collections.Counter(), [], 0
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with pq.ParquetWriter(tmp, schema, compression="zstd") as w, \
            mp.get_context("spawn").Pool(a.workers, maxtasksperchild=40) as pool:
        for i, (cols, st, b) in enumerate(pool.imap(_work, [(a.input, g) for g in range(n_groups)]), 1):
            rss = max(rss, st.pop("max_rss_mb"))
            total += st
            bad += b
            rows.update(cols["kind"])
            if cols["kind"]:
                w.write_table(pa.table(cols, schema=schema))
            if i % 20 == 0 or i == n_groups:
                print(f"{i}/{n_groups} groups, {total['submissions']} submissions, {time.time() - t0:.0f}s",
                      file=sys.stderr, flush=True)
    tmp.replace(out)
    keys = ["submissions", "parse_failures", "c_source", "hex_decoded", "timeouts", "skipped_too_large", "errors"]
    stats = {"input": a.input, **{k: total[k] for k in keys}, "rows": sum(rows.values()),
             "rows_per_kind": {k: rows[k] for k in KINDS}, "not_processed": bad,
             "seconds": round(time.time() - t0, 1), "workers": a.workers, "max_worker_rss_mb": rss}
    Path(a.stats).write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
