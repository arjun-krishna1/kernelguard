"""Best-effort static values of Python expressions, for `[..., "install", pkg]` and friends.

Purely syntactic: looks up literals bound to a name in the same or an enclosing function,
elements of literal lists it is looped over, and literal arguments at call sites of the
enclosing function. Nothing is evaluated. Unknown parts become "{}".
"""
from __future__ import annotations

import ast
import shlex

DYN = "{}"
MAX_DEPTH = 14
CAP = 24          # most alternative values kept for one expression
MAX_LEN = 4000
BUDGET = 4000     # expression nodes looked at per visited AST node
FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
LISTS = (ast.List, ast.Tuple, ast.Set)


def dotted(node) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) \
            and isinstance(node.args[0].value, str):
        f = dotted(node.func)
        if f == "__import__" or f.endswith("import_module"):
            parts.append(node.args[0].value)
            return ".".join(reversed(parts))
    return "?." + ".".join(reversed(parts)) if parts else ""


class Resolver:
    def __init__(self, tree: ast.AST, aliases: dict[str, str]):
        self.tree, self.aliases = tree, aliases
        self.built = False
        self.budget = BUDGET

    def canon(self, node) -> str:
        """Dotted name of a callee with import aliases expanded."""
        d = dotted(node)
        head, _, rest = d.partition(".")
        real = self.aliases.get(head)
        return (real + ("." + rest if rest else "")) if real else d

    def _build(self) -> None:
        self.built = True
        self.parent = {0: None}
        self.node_fid = {}
        self.bind: dict[tuple[int, str], list] = {}
        self.grow: dict[tuple[int, str], list] = {}
        self.funcs: dict[str, list] = {}
        calls = []
        stack = [(self.tree, 0)]
        order = []
        while stack:
            node, fid = stack.pop()
            order.append((node, fid))
            inner = fid
            if isinstance(node, FUNCS):
                inner = id(node)
                self.parent[inner] = fid
                if not isinstance(node, ast.Lambda):
                    self.funcs.setdefault(node.name, []).append(node)
            for ch in ast.iter_child_nodes(node):
                stack.append((ch, inner))
        for node, fid in order:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    self._target(t, ("val", node.value, (), fid), fid)
            elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
                self._target(node.target, ("val", node.value, (), fid), fid)
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
                self._target(node.target, ("elt", node.iter, (), fid), fid)
            elif isinstance(node, ast.withitem) and node.optional_vars is not None:
                self._target(node.optional_vars, ("val", node.context_expr, (), fid), fid)
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                self.grow.setdefault((fid, node.target.id), []).append((node.value, fid, True))
            elif isinstance(node, ast.Call):
                f = node.func
                if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) \
                        and f.attr in ("append", "extend") and node.args:
                    self.grow.setdefault((fid, f.value.id), []).append((node.args[0], fid, f.attr == "extend"))
                calls.append((node, fid))
                self.node_fid[id(node)] = fid
            elif isinstance(node, FUNCS):
                a = node.args
                pos = a.posonlyargs + a.args
                for p, d in zip(pos[len(pos) - len(a.defaults):], a.defaults):
                    self.bind.setdefault((id(node), p.arg), []).append(("val", d, (), fid))
                for p, d in zip(a.kwonlyargs, a.kw_defaults):
                    if d is not None:
                        self.bind.setdefault((id(node), p.arg), []).append(("val", d, (), fid))
        for call, fid in calls:
            fname = call.func.id if isinstance(call.func, ast.Name) else (
                call.func.attr if isinstance(call.func, ast.Attribute) else None)
            for fn in self.funcs.get(fname, ()):
                pos = [p.arg for p in fn.args.posonlyargs + fn.args.args]
                if isinstance(call.func, ast.Attribute) and pos[:1] in (["self"], ["cls"]):
                    pos = pos[1:]
                for i, v in enumerate(call.args):
                    if isinstance(v, ast.Starred):
                        break
                    if i < len(pos):
                        self.bind.setdefault((id(fn), pos[i]), []).append(("val", v, (), fid))
                    elif fn.args.vararg:
                        self.grow.setdefault((id(fn), fn.args.vararg.arg), []).append((v, fid, False))
                for kw in call.keywords:
                    if kw.arg:
                        self.bind.setdefault((id(fn), kw.arg), []).append(("val", kw.value, (), fid))

    def fid_of(self, target) -> int:
        """Function id enclosing a node (used where the caller did not track it)."""
        if not self.built:
            self._build()
        return self.node_fid.get(id(target), 0)

    def _target(self, t, entry, fid) -> None:
        if isinstance(t, ast.Name):
            self.bind.setdefault((fid, t.id), []).append(entry)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for i, e in enumerate(t.elts):
                self._target(e, (entry[0], entry[1], entry[2] + (i,), entry[3]), fid)

    def _lookup(self, table, name, fid):
        if not self.built:
            self._build()
        while fid is not None:
            v = table().get((fid, name))
            if v:
                return v
            fid = self.parent.get(fid)
        return []

    def bindings(self, name, fid):
        """[(node, fid)] the name may be bound to."""
        out = []
        for how, node, path, f in self._lookup(lambda: self.bind, name, fid):
            nodes = [(node, f)] if how == "val" else self.elements(node, f)
            for i in path:
                nodes = [(n.elts[i], g) for n, g in nodes if isinstance(n, LISTS) and i < len(n.elts)]
            out += nodes
            if len(out) > 4 * CAP:
                break
        return out

    def elements(self, node, fid, depth=0):
        """[(element node, fid)] of a literal iterable expression."""
        self.budget -= 1
        if depth > MAX_DEPTH or self.budget < 0:
            return []
        if isinstance(node, LISTS):
            return [(e, fid) for e in node.elts]
        if isinstance(node, ast.Dict):
            return [(k, fid) for k in node.keys if k is not None]
        if isinstance(node, ast.Name):
            out = []
            for n, f in self.bindings(node.id, fid):
                out += self.elements(n, f, depth + 1)
            return out
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in ("list", "tuple", "sorted", "set", "reversed") and node.args:
                return self.elements(node.args[0], fid, depth + 1)
            if isinstance(f, ast.Attribute) and f.attr in ("items", "values", "keys"):
                src = [(f.value, fid)] if isinstance(f.value, ast.Dict) else \
                    self.bindings(f.value.id, fid) if isinstance(f.value, ast.Name) else []
                pick = {"items": lambda k, v: ast.Tuple([k, v]), "values": lambda k, v: v, "keys": lambda k, v: k}[f.attr]
                return [(pick(k, v), g) for n, g in src if isinstance(n, ast.Dict)
                        for k, v in zip(n.keys, n.values) if k is not None]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self.elements(node.left, fid, depth + 1) + self.elements(node.right, fid, depth + 1)
        return []

    def values(self, node, fid, depth=0) -> list[str]:
        """Possible string values, with "{}" for unknown parts."""
        self.budget -= 1
        if depth > MAX_DEPTH or self.budget < 0:
            return [DYN]
        d = depth + 1
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bytes):
                return [v[:MAX_LEN].decode("latin-1")]
            return [v[:MAX_LEN] if isinstance(v, str) else str(v)]
        if isinstance(node, ast.JoinedStr):
            return self._cat([self.values(p.value, fid, d) if isinstance(p, ast.FormattedValue)
                              else self.values(p, fid, d) for p in node.values])
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Add):
                return self._cat([self.values(node.left, fid, d), self.values(node.right, fid, d)])
            if isinstance(node.op, ast.Div):
                return self._cat([self.values(node.left, fid, d), ["/"], self.values(node.right, fid, d)])
            if isinstance(node.op, ast.Mod):
                return [v.replace("%s", DYN).replace("%d", DYN) for v in self.values(node.left, fid, d)]
            return [DYN]
        if isinstance(node, ast.IfExp):
            return (self.values(node.body, fid, d) + self.values(node.orelse, fid, d))[:CAP]
        if isinstance(node, ast.BoolOp):
            return [x for v in node.values for x in self.values(v, fid, d)][:CAP]
        if isinstance(node, ast.Name):
            out = []
            for n, f in self.bindings(node.id, fid):
                for v in self.values(n, f, d):
                    if v not in out:
                        out.append(v)
                if len(out) >= CAP:
                    break
            return out[:CAP] or [DYN]
        if isinstance(node, ast.Attribute):
            if node.attr == "__file__":
                return ["/<module:%s>/__init__.py" % (self.canon(node.value) or "?")]
            if node.attr == "parent":
                return [v.rsplit("/", 1)[0] if "/" in v else DYN for v in self.values(node.value, fid, d)]
            if node.attr == "name":
                return self.values(node.value, fid, d)
            return [DYN]
        if isinstance(node, ast.Call):
            c = self.canon(node.func)
            tail = c.rsplit(".", 1)[-1]
            a = node.args
            if tail == "join" and c.endswith("path.join") and a:
                parts = []
                for x in a:
                    parts += [["/"], self.values(x, fid, d)]
                return self._cat(parts[1:])
            if tail in ("Path", "PurePath", "str", "fspath", "abspath", "realpath", "normpath", "expanduser",
                        "expandvars", "open", "strip", "resolve", "absolute", "encode"):
                src = a[0] if a else (node.func.value if isinstance(node.func, ast.Attribute) else None)
                if src is not None and tail != "open":
                    return self.values(src, fid, d)
                return [DYN]
            if tail == "join" and a and isinstance(node.func, ast.Attribute) \
                    and isinstance(node.func.value, ast.Constant) and isinstance(node.func.value.value, str):
                return [node.func.value.value.join(self.argv(a[0], fid, d))[:MAX_LEN]]
            if c == "chr" and a and isinstance(a[0], ast.Constant) and isinstance(a[0].value, int) \
                    and 0 < a[0].value < 0x110000:
                return [chr(a[0].value)]
            if tail == "dirname" and a:
                return [v.rsplit("/", 1)[0] if "/" in v else DYN for v in self.values(a[0], fid, d)]
            if tail in ("gettempdir",):
                return ["/tmp"]
            if tail in ("mkdtemp", "mkstemp", "TemporaryDirectory", "NamedTemporaryFile"):
                return ["/tmp/{}"]
            if tail == "home":
                return ["~"]
            if tail == "find_library" and a:
                return ["lib%s.so" % v for v in self.values(a[0], fid, d)]
            if tail == "format" and isinstance(node.func, ast.Attribute):
                return self.values(node.func.value, fid, d)
            if tail == "get" and c.endswith("environ.get") or tail == "getenv":
                return self.values(a[1], fid, d) if len(a) > 1 else [DYN]
        return [DYN]

    @staticmethod
    def _cat(parts) -> list[str]:
        out = [""]
        for alts in parts:
            out = [(o + a)[:MAX_LEN] for o in out for a in (alts or [DYN])][:CAP]
        return out

    def argv(self, node, fid, depth=0) -> list[str]:
        """Flatten a list-building expression into words."""
        self.budget -= 1
        if depth > MAX_DEPTH or self.budget < 0:
            return [DYN]
        d = depth + 1
        if isinstance(node, LISTS):
            out = []
            for e in node.elts[:400]:
                out += self.argv(e.value, fid, d) if isinstance(e, ast.Starred) else self.values(e, fid)
            return out
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self.argv(node.left, fid, d) + self.argv(node.right, fid, d)
        if isinstance(node, ast.IfExp):
            return self.argv(node.body, fid, d) + self.argv(node.orelse, fid, d)
        if isinstance(node, ast.Name):
            out = []
            for n, f in self.bindings(node.id, fid):
                if isinstance(n, (*LISTS, ast.BinOp, ast.Name, ast.Call, ast.IfExp)):
                    out += self.argv(n, f, d)
            return (out + self.grown(node.id, fid, d)) or [DYN]
        if isinstance(node, ast.Call):
            c = self.canon(node.func)
            if c.rsplit(".", 1)[-1] in ("split", "list", "tuple", "sorted"):
                src = node.args[0] if node.args else getattr(node.func, "value", None)
                if c.endswith("split"):
                    if not c.startswith("shlex") and isinstance(node.func, ast.Attribute):
                        src = node.func.value
                    out = []
                    for v in self.values(src, fid) if src is not None else []:
                        try:
                            out += shlex.split(v)
                        except ValueError:
                            out += v.split()
                    return out or [DYN]
                return self.argv(src, fid, d) if src is not None else [DYN]
        return [DYN]

    def grown(self, name, fid, depth=0) -> list[str]:
        """Words added later with .append / .extend / +=."""
        out = []
        for v, f, many in self._lookup(lambda: self.grow, name, fid)[:50]:
            out += self.argv(v, f, depth + 1) if many else self.values(v, f)
        return out
