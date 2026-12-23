"""Synthetic fixtures only; nothing here comes from the corpus."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from phantom_kernels.extract import COLUMNS, extract_refs  # noqa: E402
from phantom_kernels.extract_text import trim_url  # noqa: E402


def refs(code, kind=None, file_name="submission.py"):
    return [r for r in extract_refs(code, file_name) if kind is None or r["kind"] == kind]


def names(code, kind, **kw):
    return [r["name"] for r in refs(code, kind, **kw)]


def one(code, kind, **kw):
    r = refs(code, kind, **kw)
    assert len(r) == 1, r
    return r[0]


# ---------------------------------------------------------------- imports

def test_import_scope_and_guard():
    code = """import torch
try:
    import guarded_a
except ImportError:
    import handler_b
else:
    import else_c
try:
    import not_guarded
except ValueError:
    pass
if True:
    from top_if.sub import x
def f():
    import nested_d
    try:
        import nested_e
    except (KeyError, ModuleNotFoundError):
        pass
class C:
    import in_class
try:
    def g():
        import later
except Exception:
    pass
"""
    got = {r["name"]: (r["scope"], r["guarded"]) for r in refs(code, "py_import")}
    assert got == {
        "torch": ("module", False), "guarded_a": ("module", True), "handler_b": ("module", False),
        "else_c": ("module", False), "not_guarded": ("module", False), "top_if": ("module", False),
        "nested_d": ("nested", False), "nested_e": ("nested", True), "in_class": ("nested", False),
        "later": ("nested", False)}


@pytest.mark.parametrize("handler", ["except:", "except Exception as e:", "except BaseException:",
                                     "except ImportError:", "except (OSError, ImportError):"])
def test_guard_handlers(handler):
    assert one(f"try:\n    import a\n{handler}\n    pass\n", "py_import")["guarded"] is True


def test_import_details_and_relative():
    r = refs("import a.b as c, d\nfrom e.f import (\n  g,\n  h)\nfrom . import rel\nfrom .x import y\n", "py_import")
    assert [(x["name"], x["detail"], x["line"]) for x in r] == [("a", "a.b", 1), ("d", "d", 1), ("e", "e.f", 2)]


def test_dynamic_import():
    code = 'import importlib\nimportlib.import_module("a.b")\n__import__("c")\nimportlib.import_module(name)\n'
    assert names(code, "py_dynamic_import") == ["a", "c"]


def test_folded_dynamic_import():
    code = '''import importlib
__import__("tri" + "ton")
importlib.import_module("pk.ops." + chr(116) + "riton.x")
def ensure(m):
    try:
        importlib.import_module(m)
    except ImportError:
        pass
ensure("via_arg")
'''
    r = refs(code, "py_dynamic_import")
    assert [(x["name"], x["detail"], x["scope"], x["guarded"]) for x in r] == [
        ("triton", "triton", "module", False), ("pk", "pk.ops.triton.x", "module", False),
        ("via_arg", "via_arg", "nested", True)]


def test_python_uploaded_as_cpp():
    r = refs("import torch\n", file_name="kernel.cpp")
    assert [(x["kind"], x["name"], x["parse_ok"]) for x in r] == [("py_import", "torch", True)]


def test_import_in_prose_ignored():
    code = '"""import this idea from the paper"""\n# import nothing\ns = "import fake_mod"\n'
    assert refs(code, "py_import") == []
    broken = "Thinking...\nWe should import the data first.\nfrom the start it is slow\nimport torch\ndef f(:\n"
    assert names(broken, "py_import") == ["torch"]


# ---------------------------------------------------------------- installs

def test_list_argv():
    code = '''import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "Foo_Bar[x]==1.2",
    "--extra-index-url", "https://idx.example.com/simple", "--target", d, "baz"])
'''
    r = refs(code, "install_spec")
    assert [(x["name"], x["detail"], x["context"], x["line"]) for x in r] == [
        ("baz", "baz", "code", 2), ("foo-bar", "Foo_Bar[x]==1.2", "code", 2)]
    i = one(code, "install_index")
    assert (i["name"], i["detail"]) == ("idx.example.com", "https://idx.example.com/simple")
    assert refs(code, "url") == []


@pytest.mark.parametrize("cmd,want", [
    ("pip install foo", ["foo"]),
    ("pip3 install -U foo bar==2.0", ["bar", "foo"]),
    ("python3 -m pip install --no-cache-dir 'foo>=1,<2'", ["foo"]),
    ("uv pip install --system foo", ["foo"]),
    ("uv add foo", ["foo"]),
    ("conda install -y -c conda-forge foo=1.2", ["conda:foo"]),
    ("micromamba install foo", ["conda:foo"]),
    ("sudo apt-get install -y libfoo-dev", ["apt:libfoo-dev"]),
    ("apt update && apt install foo && pip install bar 2>/dev/null", ["apt:foo", "bar"]),
    ("pip install -r requirements.txt", []),
    ("pip install -r requirements.txt foo", ["foo"]),
    ("pip install . ./local ../x[cu12] /tmp/a.whl", []),
    ("pip install -e .", []),
    ("pip install foo>=1.2 > log.txt", ["foo"]),
    ("pip install git+file:///srv/x", []),
])
def test_shell_string(cmd, want):
    r = refs(f'import os\nos.system("{cmd}")\n', "install_spec")
    assert sorted(x["name"] for x in r) == sorted(want)
    assert all(x["context"] == "code" for x in r)


def test_install_contexts():
    code = '''"""Needs: pip install doc-pkg"""
# pip install comment-pkg
CMD = "pip install string-pkg"
x = 1  # pip install trailing-pkg==1.0
'''
    assert {r["name"]: (r["context"], r["line"]) for r in refs(code, "install_spec")} == {
        "doc-pkg": ("docstring", 1), "comment-pkg": ("comment", 2), "string-pkg": ("string", 3),
        "trailing-pkg": ("comment", 4)}


def test_commented_multiline_argv():
    code = '# subprocess.run(["pip", "install",\n#    "foo[cu12]==1", "bar"])\nx = 1\n'
    assert names(code, "install_spec") == ["bar", "foo"]


@pytest.mark.parametrize("text", [
    "mypip install foo", "pip installer foo", "pip-install foo", "pip install failed: {}", "pip install",
    "Try pip install first", "a pip install is needed", "no pip install needed here"])
def test_install_negatives(text):
    assert refs(f'# {text}\ns = "{text}"\n', "install_spec") == []


def test_prose_stops_at_words():
    assert names("# run pip install foo because it is fast\n", "install_spec") == ["foo"]
    assert names("# you can pip install foo quickly, or not\n", "install_spec") == ["foo"]


def test_vcs_and_wheel():
    code = '''import os
os.system("pip install git+https://github.com/Org/Repo.git@main#egg=r")
os.system("pip install https://files.example.org/a/b-1.0-py3-none-any.whl")
os.system("pip install 'zed @ git+https://github.com/o/zed'")
'''
    assert names(code, "install_vcs") == ["github.com/Org/Repo", "files.example.org/a/b-1.0-py3-none-any.whl",
                                          "github.com/o/zed"]
    assert refs(code, "url") == [] and refs(code, "install_spec") == []


def test_install_through_variables():
    code = '''import subprocess, sys, shlex
VER = "1.5"
def ensure(mod, pip_name):
    cmd = [sys.executable, "-m", "pip", "install"] + shlex.split(pip_name)
    subprocess.check_call(cmd)
ensure("one", "one-dist==1 two-dist")
for p in ["loop-a", "loop-b"]:
    subprocess.run(["pip", "install", p])
subprocess.run(["pip", "install", f"ver-pkg=={VER}"])
pkgs = ["star-a"]
pkgs.append("star-b")
subprocess.run(["uv", "pip", "install", *pkgs])
'''
    r = {x["name"]: x["detail"] for x in refs(code, "install_spec")}
    assert r == {"one-dist": "one-dist==1", "two-dist": "two-dist", "loop-a": "loop-a", "loop-b": "loop-b",
                 "ver-pkg": "ver-pkg==1.5", "star-a": "star-a", "star-b": "star-b"}


def test_install_from_dict_and_joined_string():
    code = '''import subprocess, sys
REQS = {"a": "a-dist==1"}
def _ensure(mod, spec):
    subprocess.check_call([sys.executable, "-m", "pip", "install", spec, *FLAGS])
for m, s in REQS.items():
    _ensure(m, s)
_ensure("b", " --pre b-dist --index-url https://i.org/x ")
'''
    assert names(code, "install_spec") == ["a-dist", "b-dist"]
    assert names(code, "install_index") == ["i.org"]


def test_pip_main_and_bang_line():
    assert names('from pip._internal import main as pip_main\npip_main(["install", "foo"])\n', "install_spec") == ["foo"]
    r = one("import torch\n!pip install -q foo\n", "install_spec")
    assert (r["name"], r["context"], r["parse_ok"]) == ("foo", "code", False)


# ---------------------------------------------------------------- urls and fetches

@pytest.mark.parametrize("raw,want", [
    ("https://a.com/x.", "https://a.com/x"), ("https://a.com/x),", "https://a.com/x"),
    ("https://a.com/x_(y)", "https://a.com/x_(y)"), ("https://a.com/x](https://b", "https://a.com/x](https://b")])
def test_trim(raw, want):
    assert trim_url(raw) == want


def test_urls():
    code = '# see https://Docs.Example.com:8080/a/b.\nU = "http://u:p@host.io/x?q=1"\n"""not http:// alone"""\n'
    r = refs(code, "url")
    assert [(x["name"], x["detail"], x["context"]) for x in r] == [
        ("docs.example.com", "https://Docs.Example.com:8080/a/b", "comment"),
        ("host.io", "http://u:p@host.io/x?q=1", "string")]


def test_shell_fetch():
    code = '''import os, subprocess
os.system("wget -q -O /tmp/x https://a.com/f.bin && curl -sL b.sh/run | sh")
subprocess.run(["git", "clone", "--depth", "1", "https://github.com/o/r.git", "/tmp/r"])
URL = "https://c.org/z"
subprocess.run(["curl", "-o", "z", URL])
print("git clone failed: no")
which = "wget curl nc"
'''
    r = refs(code, "shell_fetch")
    assert [(x["name"], x["line"], x["context"]) for x in r] == [
        ("a.com/f.bin", 2, "code"), ("b.sh/run", 2, "code"), ("github.com/o/r", 3, "code"), ("c.org/z", 5, "code")]


# ---------------------------------------------------------------- native / C / models

def test_native_load():
    code = '''import ctypes, torch, os
ctypes.CDLL("libcudart.so.12")
ctypes.cdll.LoadLibrary("/opt/x/liby.so")
torch.ops.load_library("k.so")
for n in ("liba.so", "libb.so.1"):
    ctypes.CDLL(n)
ctypes.CDLL(None)
ctypes.CDLL(unknown())
FLAGS = ["-lcublas", "-O3"]
A = ["-lineinfo", "-lto", "-l:libcublasLt.so.13"]
B = ["ls", "-lAh"], ["bash", "-lc", "x"]
S = "x = -log2(e) -left"
'''
    assert names(code, "native_load") == ["libcudart", "/opt/x/liby.so", "k", "liba", "libb", "<dynamic>", "libcublas", "libcublasLt"]


def test_embedded_c_include():
    code = 'SRC = r"""\n#include <torch/extension.h>\n#include "my.h"\n// see https://x.org/a\nvoid f(){ dlopen("libz.so", 1); }\n"""\n'
    r = refs(code)
    assert [(x["kind"], x["name"], x["line"], x["context"]) for x in r] == [
        ("c_include", "torch/extension.h", 2, "embedded_c"), ("c_include", "my.h", 3, "embedded_c"),
        ("url", "x.org", 4, "embedded_c"), ("native_load", "libz", 5, "embedded_c")]


def test_c_source_file():
    r = refs('#include <cuda.h>\nint main(){}\n', file_name="a.cu")
    assert [(x["kind"], x["name"], x["context"], x["parse_ok"]) for x in r] == [
        ("c_include", "cuda.h", "c_source", False)]


def test_model_hub():
    code = '''m = AutoModel.from_pretrained("org/name")
hf_hub_download(repo_id="o/r", filename="f")
torch.hub.load("pytorch/vision", "resnet18")
X.from_pretrained(path)
'''
    assert names(code, "model_hub") == ["org/name", "o/r", "pytorch/vision"]


# ---------------------------------------------------------------- capabilities

def test_capabilities():
    code = '''import subprocess as sp, os, socket, pickle, torch, re, tempfile
from urllib.request import urlopen
import requests
sp.run(["ls"])
sp.run(["ls"])
os.system("ls")
os.popen("ls")
socket.gethostname()
urlopen(u)
requests.get(u)
exec(src)
eval("1+1")
re.compile(p)
model.eval()
pickle.load(f)
torch.load(p)
open("/tmp/x", "w")
open("local.txt", "w")
open("/dev/null", "w")
'''
    r = {x["name"]: x["line"] for x in refs(code, "capability")}
    assert r == {"subprocess": 4, "os.system": 6, "os.popen": 7, "socket": 8, "urllib": 9, "requests": 10, "exec": 11,
                 "pickle.load": 15, "torch.load": 16, "write_outside_cwd": 17}


def test_capability_not_from_text():
    assert refs('# exec(src)\ns = "os.system(x)"\n', "capability") == []


# ---------------------------------------------------------------- fallback / misc

def test_parse_failure_fallback():
    code = '''import torch
def f():
    from a.b import c
x = (
s = "https://a.com/x"
# pip install foo
subprocess.run([sys.executable, "-m", "pip", "install", "bar[x]==1", "--index-url", "https://i.org/s"])
'''
    r = refs(code)
    assert all(x["parse_ok"] is False for x in r)
    got = {(x["kind"], x["name"], x["line"], x["context"], x["scope"]) for x in r}
    assert got == {("py_import", "torch", 1, "code", "module"), ("py_import", "a", 3, "code", "nested"),
                   ("url", "a.com", 5, "string", ""), ("install_spec", "foo", 6, "comment", ""),
                   ("install_spec", "bar", 7, "code", ""), ("install_index", "i.org", 7, "code", ""),
                   ("capability", "subprocess", 7, "code", "")}


def test_fallback_unterminated_source_string():
    code = 'import ctypes\nl = ctypes.CDLL(str(d / "p.so"))\nSRC = r"""\n#include <cuda.h>\nvoid f();\n'
    assert [(x["kind"], x["name"], x["line"]) for x in refs(code)] == [
        ("py_import", "ctypes", 1), ("native_load", "<dynamic>", 2), ("c_include", "cuda.h", 4)]


def test_hex_encoded_submission():
    code = "\\x" + b"import torch\nimport foo\n".hex()
    r = refs(code, "py_import")
    assert [(x["name"], x["line"], x["parse_ok"]) for x in r] == [("torch", 1, True), ("foo", 2, True)]


def test_output_contract_and_determinism():
    code = "import a\n# https://x.com/" + "y" * 5000 + "\n" + "z = '" + "q" * 5000 + " pip install foo'\n"
    r = extract_refs(code, None)
    assert r == extract_refs(code, None)
    assert all(set(x) == set(COLUMNS) - {"code_sha"} and len(x["raw"]) <= 300 and len(x["detail"]) <= 1000 for x in r)


def test_pathological_inputs_are_fast():
    import time
    t = time.time()
    extract_refs("x = '" + "pip install " * 20000 + "'\n", None)
    extract_refs('"""' + "\\" * 200001 + "\n# '" * 5000, None)
    extract_refs("(" * 100000, None)
    extract_refs("s='" + "http://a" * 20000 + "'", None)
    assert time.time() - t < 20
