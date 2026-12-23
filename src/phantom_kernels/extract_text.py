"""Text-level reference finders: shell commands, URLs, includes, linker flags.

Everything here works on plain text with regexes and small hand-written scanners.
Submission text is untrusted data: nothing is executed, imported or compiled.
"""
from __future__ import annotations

import re
from itertools import islice

DYN = "{}"                 # stands for any value that is not statically known
MAX_COMMANDS = 500         # per string / comment block, bounds work on hostile input
DYNAMIC_NAME = "<dynamic>"  # `name` of a reference whose whole target is unknown

# --------------------------------------------------------------------------- URLs

URL_RE = re.compile(r"""(?:git\+)?(?:https?|git|ftps?|ssh)://[^\s"'<>`\\|^\x00-\x1f]+""", re.I)
SCP_RE = re.compile(r"\bgit@([\w.-]+\.\w+):([\w./~-]+)")
_SCHEME = re.compile(r"^(?:git\+)?[a-z][a-z0-9+.-]*://", re.I)


def trim_url(u: str) -> str:
    """Drop sentence punctuation and unbalanced closers from the end of a URL."""
    while u:
        c = u[-1]
        if c in ".,;:!?*'\"\u2026\u3002\uff0c\uff09\u2014":
            u = u[:-1]
        elif c in ")]}" and u.count(c) > u.count({")": "(", "]": "[", "}": "{"}[c]):
            u = u[:-1]
        else:
            break
    # markdown `[x](url)` / `(url).` / `url),(` leave an unbalanced closer in the middle
    depth = 0
    for i, c in enumerate(u):
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth < 0:
                return trim_url(u[:i])
    return u


def split_url(u: str) -> tuple[str, str]:
    """(host, path) with scheme, credentials, port, query and fragment removed."""
    m = SCP_RE.match(u)
    if m:
        return m.group(1).lower(), "/" + m.group(2)
    rest = _SCHEME.sub("", u)
    rest = re.split(r"[?#]", rest, maxsplit=1)[0]
    host, _, path = rest.partition("/")
    host = host.rsplit("@", 1)[-1]
    host = re.sub(r":\d*$", "", host).lower().rstrip(".,")
    return host, ("/" + path if path else "")


def host_ok(host: str) -> bool:
    return bool(re.fullmatch(r"[\w{}-]+(?:\.[\w{}-]+)+|localhost", host)) and host.strip("{}.") != ""


def host_path(u: str) -> str:
    host, path = split_url(u)
    if not re.search(r"\w", host) or host.startswith("$("):
        return DYNAMIC_NAME
    path = path.rstrip("/")
    path = re.sub(r"\.git(?:@[^/]*)?$", "", path)
    path = re.sub(r"(?<=.)@[^/]*$", "", path)
    return host + path


def find_urls(text: str):
    """Yield (offset, url)."""
    if "://" in text:
        for m in URL_RE.finditer(text):
            u = trim_url(m.group(0))
            host = split_url(u)[0]
            if host_ok(host) or (host == DYN and len(u) > 10):
                yield m.start(), u
    if "git@" in text:
        for m in SCP_RE.finditer(text):
            if "://" not in text[max(0, m.start() - 8):m.start()]:
                yield m.start(), trim_url(m.group(0))


# ---------------------------------------------------------------- requirement specs

_REQ = re.compile(
    r"^([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"       # name
    r"\s*(\[[^\]]*\])?\s*"                                  # extras
    r"((?:===|==|~=|!=|<=|>=|<|>)\s*[\w.*+!{}-]*(?:\s*,\s*(?:==|~=|!=|<=|>=|<|>)\s*[\w.*+!{}-]*)*)?"
    r"\s*(;.*)?$")
_CONDA_REQ = re.compile(
    r"^(?:[\w./-]+::)?([A-Za-z0-9_](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"((?:==?|>=|<=|<|>|!=)[\w.*+,=<>!|-]*)?$")
_APT_REQ = re.compile(r"^([a-z0-9][a-z0-9+.-]+)(?::\w+)?((?:=|/)[\w.:~+*-]+)?$")

# Words that follow "pip install" in prose rather than in a command.
STOP = frozenset("""
a an the this that these those it its and or but not no to from of for with without via in into on onto
at by as is are was were be been being has have had if then else when while where which who so because
due since until first second then next last again now later here there also just only still already
failed fails fail failure failing error errors errored exception ok okay done success succeeded successful
successfully completed complete finished skipped skip skipping timeout timed step steps stage phase
deps dep dependencies dependency package packages pkg pkgs module modules library libraries wheel wheels
command commands cmd call calls attempt attempts needed necessary required requires require allowed
available unavailable possible works work working worked does do did doesn't don't can can't cannot could
should would will won't may might must rc returned return returncode output result results log logs
quickly fallback path way approach method inside outside during before after instead other another
something anything everything your my our their them me you we i he any all some each every both
latest newest correct missing blocked disabled enabled off didn't isn't wasn't stdout stderr
hook hooks script scripts process subprocess runtime time overhead warning info support using use used
tail head took takes started starting start running exit exited code codes version versions line lines
target targets location dir directory below above same new old stuff things
likely clone doesn check checks examine structure feasibility temp network egress newer older exc extras
alternatives probe probes probing test tests tested manually please
""".split())

_VALUE_OPTS = frozenset("""
-r --requirement --requirements -c --constraint --constraints --override --overrides -t --target --platform
--python-version --implementation --abi --root --prefix --src --upgrade-strategy --no-binary --only-binary
--progress-bar --proxy --timeout --retries --cache-dir --log --cert --client-cert --config-settings
--config-setting --global-option --build-option --install-option --use-feature --use-deprecated
--exists-action --trusted-host --python -p --torch-backend --index-strategy --keyring-provider --group
--resolver --report --default-timeout --prerelease --link-mode --extra --upgrade-package --reinstall-package
--refresh-package --exclude-newer --root-user-action --resume-retries --uploaded-prior-to
""".split())
_CONDA_VALUE_OPTS = frozenset("-n --name -p --prefix -c --channel --file --solver --platform --subdir".split())
_APT_VALUE_OPTS = frozenset("-o --option -t --target-release --default-release -c --config-file".split())
_INDEX_OPTS = frozenset("-i --index-url --extra-index-url -f --find-links --index --default-index --pypi-url".split())


def normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _is_url(tok: str) -> bool:
    return bool(re.match(r"(?:git|hg|svn|bzr)\+|https?://|file://|ssh://|git@", tok, re.I))


def parse_requirements(tool: str, args: list[str], prose: bool = False, first_only: bool = False):
    """Interpret install-command arguments.

    Yields (kind, name, detail). `prose` stops at the first word that does not look like a
    requirement; `first_only` additionally accepts later words only if they look like package
    names rather than English (contain a digit, hyphen, extras or a version).
    """
    out: list[tuple[str, str, str]] = []
    value_opts = {"conda": _CONDA_VALUE_OPTS, "apt": _APT_VALUE_OPTS}.get(tool, _VALUE_OPTS)
    i, n_req = 0, 0
    while i < len(args):
        tok = args[i].strip()
        i += 1
        if not tok or tok == DYN:
            continue
        if tool == "pip" and re.search(r"\s", tok) and not _REQ.match(tok) and " @ " not in tok:
            args = args[:i] + tok.split() + args[i:]     # several arguments passed as one string
            continue
        ended = False
        if prose:
            if tok in ("...", "\u2026", "-", "--", "\u2014", "\u2013", "=>", "->", "\u2192", ":"):
                break
            t2 = tok.rstrip(".,:;!?)\u2026")
            if tok.startswith("("):
                break
            ended = t2 != tok
            tok = t2
            if not tok:
                break
        if tok.startswith("-"):
            opt, eq, val = tok.partition("=")
            if tool == "pip" and opt in _INDEX_OPTS:
                if not eq and i < len(args):
                    val = args[i].strip()
                    i += 1
                if opt in ("--index", "--default-index") and "=" in val and "://" in val.split("=", 1)[1]:
                    val = val.split("=", 1)[1]          # uv: --index name=url
                val = trim_url(val) if "://" in val else val
                if "://" in val:
                    host = split_url(val)[0]
                    out.append(("install_index", host if host != DYN else DYNAMIC_NAME, val))
                elif val and set(val) <= set(DYN):
                    out.append(("install_index", DYNAMIC_NAME, val))
                continue                                 # local --find-links directories are ignored
            if tool == "pip" and opt in ("-e", "--editable"):
                if eq:
                    args = args[:i] + [val] + args[i:]
                continue                                 # its value is parsed as a requirement
            if opt in value_opts and not eq:
                i += 1
            if ended:
                break
            continue
        # PEP 508 direct reference: "name @ url", possibly split over tokens
        m = re.match(r"^[\w.\[\],-]+\s*@\s*(\S+)$", tok)
        if m and _is_url(m.group(1)):
            out.append(("install_vcs", host_path(m.group(1)), tok))
            n_req += 1
            continue
        if i + 1 < len(args) and args[i].strip() == "@" and _is_url(args[i + 1].strip()):
            u = args[i + 1].strip()
            out.append(("install_vcs", host_path(u), f"{tok} @ {u}"))
            i += 2
            n_req += 1
            continue
        if _is_url(tok):
            if not re.match(r"(?:\w+\+)?file:", tok, re.I):
                name = host_path(trim_url(tok))
                out.append(("install_vcs", name, tok))
            n_req += 1
            continue
        if tok[0] in "./~{$" or "/" in tok.split("[")[0].split(";")[0] and tool == "pip" \
                or re.search(r"\.(whl|tar\.gz|zip|txt|py|toml)$", tok):
            if prose and tok[0] not in "./~{$":
                break
            continue                                     # local path or variable
        rx = {"conda": _CONDA_REQ, "apt": _APT_REQ}.get(tool, _REQ)
        m = rx.match(tok)
        low = tok.lower()
        if not m or not re.search(r"[A-Za-z]", m.group(1)) or low in STOP and (prose or first_only):
            if prose:
                break
            continue
        if first_only and n_req and not re.search(r"[\d\-\[=<>]", tok):
            break
        prefix = {"conda": "conda:", "apt": "apt:"}.get(tool, "")
        name = normalise(m.group(1)) if tool != "apt" else m.group(1).lower()
        out.append(("install_spec", prefix + name, tok))
        n_req += 1
        if ended and prose:
            break
    return out


# --------------------------------------------------------------- shell command scan

def shell_args(text: str, pos: int, limit: int = 3000) -> tuple[list[str], int]:
    """Split the rest of a simple shell command into words, from `pos` to its end."""
    out: list[str] = []
    cur: list[str] = []
    have = False
    n = min(len(text), pos + limit)
    i = pos
    while i < n:
        c = text[i]
        if c == "\\" and i + 1 < n:
            if text[i + 1] == "\n":                      # line continuation
                if have:
                    out.append("".join(cur)); cur, have = [], False
                i += 2
                while i < n and text[i] in " \t#":
                    i += 1
                continue
            if text[i + 1] in "\"'":                     # escaped quote closes nothing: skip it
                i += 2
                continue
            cur.append(text[i + 1]); have = True
            i += 2
            continue
        if c in "\"'":
            j = text.find(c, i + 1, n)
            nl = text.find("\n", i + 1, n)
            if j < 0 or (0 <= nl < j):
                break                                    # quote belongs to an enclosing literal
            cur.append(text[i + 1:j]); have = True
            i = j + 1
            continue
        if c in "\n;|&`" or c == "#" and not have:
            break
        if c == ")" and "(" not in "".join(cur):
            break
        if c in "<>":
            w = "".join(cur)
            if not have or w.isdigit():
                cur, have = [], False                    # redirection ends the arguments we need
                break
            # `foo>=1.2` unquoted: treat as a specifier, `foo>file` as a redirect
            if text[i + 1:i + 2] != "=" and not re.match(r"\s*\d", text[i + 1:i + 4]):
                break
        if c in " \t":
            if have:
                out.append("".join(cur)); cur, have = [], False
            i += 1
            continue
        cur.append(c); have = True
        i += 1
    if have:
        out.append("".join(cur))
    return out, i


_OPT = r"(?:[ \t]+-{1,2}[\w-]+(?:=\S+)?)*"
INSTALL_RE = re.compile(
    r"(?<![\w.\-])(?:"
    r"(?P<pip>(?:uv[ \t]+)?(?:[\w./{}-]*/)?pip3?(?:\.\d+)?" + _OPT + r"[ \t]+install)"
    r"|(?P<uv>uv[ \t]+add)"
    r"|(?P<conda>(?:conda|mamba|micromamba)" + _OPT + r"[ \t]+install)"
    r"|(?P<apt>apt(?:-get)?" + _OPT + r"[ \t]+install)"
    r")(?![\w\-:=./])", re.I)
FETCH_RE = re.compile(
    r"(?<![\w.\-/])(?:/usr/bin/)?(?P<cmd>wget|curl|aria2c|git[ \t]+(?:-[cC][ \t]+\S+[ \t]+)?clone)(?=[ \t])")
_TLD = (r"(?:com|org|net|io|sh|dev|ai|site|in|run|app|co|me|xyz|edu|gov|cn|cloud|us|to|ly|gg|link|tech)")
_HOSTISH = re.compile(rf"^(?:[\w-]+\.)+{_TLD}(?::\d+)?(?:/\S*)?$|^\d+\.\d+\.\d+\.\d+(?::\d+)?(?:/\S*)?$"
                      r"|^localhost(?::\d+)?(?:/\S*)?$")
_FETCH_VALUE_OPTS = frozenset("""-o -O --output --output-document -d --data --data-raw --data-binary -H --header -A
--user-agent -X --request -m --max-time --connect-timeout -w --write-out -u --user -T --timeout -P
--directory-prefix -t --tries -b --branch --depth -C --form -F -e --referer --retry -x --proxy
--upload-file --form-string""".split())


def fetch_target(args: list[str], is_git: bool, allow_dynamic: bool, natural: bool = False) -> str | None:
    """The first URL-like argument of a download command, DYN if it is a variable, else None."""
    skip = False
    dyn = False
    for tok in args:
        if skip:
            skip = False
            continue
        if tok in _FETCH_VALUE_OPTS and not (is_git and tok in ("-o", "-O", "-d", "-t", "-P")):
            skip = True
            continue
        if tok.startswith("-"):
            continue
        if "://" in tok:
            return trim_url(tok[tok.index("://") - len(re.search(r"[a-z+]*$", tok[:tok.index("://")], re.I).group(0)):])
        if SCP_RE.match(tok) or _HOSTISH.match(tok.rstrip(".,)")):
            return tok.rstrip(".,)")
        if tok.startswith((DYN, "$")):
            dyn = True
        elif is_git or natural:
            break
        elif tok.lower() in STOP:
            return None
    return DYN if dyn and allow_dynamic else None


def _command_position(text: str, start: int) -> bool:
    """True if the command starts its line, or follows a shell operator / prompt / quote."""
    ls = text.rfind("\n", 0, start) + 1
    before = text[ls:start].rstrip()
    if not before:
        return True
    if re.search(r"(?:&&|\|\||[;|!$`(\"'%=]|^\s*[#>*\-\d.)]+|:)$", before):
        return True
    return bool(re.search(r"(?:^|[\s;&|!\"'`$(])(?:sudo|RUN|then|do|env|exec|time|yes)(?:\s+-\S+)*(?:\s+\w+=\S*)*$"
                          r"|(?:python[\d.]*|executable\}?|\{\})\s+-m$"
                          r"|(?:^|[\s;&|])\w+=\S*$", before))


def scan_shell(text: str, natural: bool):
    """Yield (start, end, kind, name, detail) for install and fetch commands in `text`.

    `natural` marks text that may be prose (comments, docstrings, message strings).
    """
    low = text
    if "install" in low or "uv" in low or "INSTALL" in low:
        for m in islice(INSTALL_RE.finditer(text), MAX_COMMANDS):
            tool = "pip" if (m.group("pip") or m.group("uv")) else ("conda" if m.group("conda") else "apt")
            args, end = shell_args(text, m.end())
            cmdpos = _command_position(text, m.start())
            for kind, name, detail in parse_requirements(tool, args, prose=natural,
                                                         first_only=natural and not cmdpos):
                yield m.start(), end, kind, name, detail
    if "wget" in low or "curl" in low or "clone" in low or "aria2c" in low:
        for m in islice(FETCH_RE.finditer(text), MAX_COMMANDS):
            args, end = shell_args(text, m.end())
            is_git = m.group("cmd").startswith("git")
            tgt = fetch_target(args, is_git, allow_dynamic=_command_position(text, m.start()),
                               natural=natural)
            if tgt:
                yield m.start(), end, "shell_fetch", host_path(tgt), tgt


# ------------------------------------------------------------ argv lists

_PIP_EXE = re.compile(r"^(?:.*/)?pip3?(?:\.\d+)?$")


def scan_argv(items: list[str]):
    """Yield (kind, name, detail) for install/fetch commands in a list-form argv."""
    base = [x.rsplit("/", 1)[-1] for x in items]
    n = len(items)
    for i, x in enumerate(items):
        tool = None
        if _PIP_EXE.match(x):
            tool = "pip"
        elif base[i] in ("conda", "mamba", "micromamba"):
            tool = "conda"
        elif base[i] in ("apt", "apt-get"):
            tool = "apt"
        elif base[i] == "uv" and i + 1 < n and items[i + 1] == "add":
            yield from parse_requirements("pip", items[i + 2:])
            return
        if tool:
            j = i + 1
            while j < n and items[j].startswith("-"):
                j += 1
            if j < n and items[j] == "install":
                yield from parse_requirements(tool, items[j + 1:])
                return
        is_git = base[i] == "git" and "clone" in items[i + 1:i + 5]
        if base[i] in ("wget", "curl", "aria2c") and (i == 0 or items[i - 1] in ("sudo", "timeout")) or is_git:
            rest = items[items.index("clone", i) + 1:] if is_git else items[i + 1:]
            tgt = fetch_target(rest, is_git, allow_dynamic=True)
            if tgt:
                yield ("shell_fetch", host_path(tgt), tgt)
            return


_TEXT_ARGV = re.compile(r"""(["'])(?:[\w./-]*/)?(?:pip3?|conda|mamba|apt|apt-get|uv|wget|curl|git)\1\s*,""")
_QUOTED = re.compile(r""""((?:[^"\\\n]|\\.)*)"|'((?:[^'\\\n]|\\.)*)'""")


def scan_text_argv(text: str):
    """List-form argv written inside text (comments, strings, unparseable files)."""
    for m in _TEXT_ARGV.finditer(text):
        end = text.find("]", m.start())
        stop = min(end if end >= 0 else len(text), m.start() + 1500)
        # extras such as "x[cu12]" contain ']' inside quotes
        pos, items = m.start(), []
        while pos < min(len(text), m.start() + 1500):
            q = _QUOTED.match(text, pos)
            if q:
                items.append(q.group(1) if q.group(1) is not None else q.group(2))
                pos = q.end()
            elif text[pos] == "]":
                break
            elif text[pos] in " \t\r\n,#frb":
                pos += 1
            else:
                nxt = re.compile(r"[,\]]").search(text, pos)
                items.append(DYN)
                if not nxt:
                    break
                pos = nxt.start()
        stop = pos
        for kind, name, detail in scan_argv(items):
            yield m.start(), stop, kind, name, detail


# ------------------------------------------------------------- C / native / model hub

INCLUDE_RE = re.compile(r"""^[ \t]*#[ \t]*include[ \t]*(?:<([^>\n]{1,200})>|"([^"\n]{1,200})")""", re.M)
DLOPEN_RE = re.compile(
    r"""\b(?:dlopen|CDLL|PyDLL|WinDLL|LoadLibrary[AW]?|load_library)\s*\(\s*[LrbfuT]?\\?(["'])([^"'\n\\]{1,300})\\?\1""")
LFLAG_RE = re.compile(r"^-l:?([A-Za-z][\w.+-]*)$")
# `-lX` words that are other flags: nvcc -lineinfo / -lto, ls -la, ...
_NOT_LIB = frozenset("a h s t l ah art tr atr rt1 t1 hr R c1 ang ineinfo to Ah aht oad-store-vectorizer".split())
_FLAGGY = re.compile(r"(?:^|\s)(?:-L\S+|-shared|-fPIC|-Wl,\S+|g\+\+|clang\+\+|gcc|clang|hipcc|nvcc|ld)(?=\s|$)")
MODEL_RE = re.compile(
    r"""\b(?P<fn>hub\.load(?!_)|hf_hub_download|snapshot_download|from_pretrained)\s*\(\s*(?:repo_id\s*=\s*|repo_or_dir\s*=\s*)?"""
    r"""(["'])([\w.-]+/[\w.:/-]+)\2""")


def lib_name(path: str) -> str:
    """libcudart.so.12 -> libcudart; absolute paths are kept as written."""
    if not path.strip("{}/. "):
        return DYNAMIC_NAME
    if path.startswith("/<module:"):                     # derived from some module's __file__
        if path.endswith("/__init__.py"):
            return DYNAMIC_NAME
    elif path.startswith("/") or re.match(r"^[A-Za-z]:\\", path):
        return path
    base = path.replace("\\", "/").rsplit("/", 1)[-1]
    base = re.sub(r"\.(?:so(?:\.[\w.{}]*)?|dll|dylib|pyd)$", "", base)
    return base if base.strip("{}._-*") else DYNAMIC_NAME


def linker_libs(s: str, whole: bool = True):
    """Yield (offset, library, flag) for -l flags in a string that is a flag or a compile command."""
    if "-l" not in s or len(s) > 20000:
        return
    toks = list(re.finditer(r"\S+", s))
    flaggy = (whole and all(t.group(0).startswith("-") for t in toks)) or bool(_FLAGGY.search(s))
    if not flaggy:
        return
    for t in toks:
        m = LFLAG_RE.match(t.group(0).strip("\"',"))
        if m and m.group(1) not in _NOT_LIB and s != "-lc":     # a lone "-lc" is `bash -lc`
            lib = lib_name(m.group(1)) if t.group(0).startswith("-l:") else m.group(1)
            yield t.start(), lib if lib.startswith("lib") else "lib" + lib, m.group(0)
