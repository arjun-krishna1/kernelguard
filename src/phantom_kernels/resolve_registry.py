"""Read-only, disk-cached PyPI metadata client.

Never installs, imports, builds or extracts anything.  Two kinds of access:

* ``project(name)``       -> https://pypi.org/pypi/<name>/json (200 and 404 both cached)
* ``wheel_listing(name)`` -> file names (zip central directory) and ``top_level.txt`` of one
  wheel, read with HTTP range requests so the wheel itself is never written to disk or run.

Every cached document carries ``fetched_at``.  Reruns are served from the cache.
"""
from __future__ import annotations

import io
import json
import re
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

USER_AGENT = "python-registry-metadata-audit/1.0"
MIN_INTERVAL = 0.12  # seconds between requests => < 10 req/s
MAX_TRIES = 6
SAFE_NAME = re.compile(r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?$")


class OfflineMiss(RuntimeError):
    """Raised when a document is not cached and the client is offline."""


def normalize(name: str) -> str:
    """PEP 503 normalisation: lowercase, runs of ``-_.`` become one ``-``."""
    return re.sub(r"[-_.]+", "-", name).lower()


def is_valid_project_name(name: str) -> bool:
    """PEP 508 name rule: ASCII letters/digits, starting and ending with one."""
    return bool(re.match(r"^([A-Z0-9]|[A-Z0-9][A-Z0-9._-]*[A-Z0-9])$", name, re.I | re.A))


def ultranormalize(name: str) -> str:
    """PyPI's own confusable folding, used to refuse 'too similar' new projects."""
    n = re.sub(r"[._-]", "", name.lower())
    return re.sub(r"o", "0", re.sub(r"[li]", "1", n))


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class _RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file, using HTTP range requests."""

    def __init__(self, client: "Registry", url: str, size: int):
        self.client, self.url, self.size, self.pos = client, url, size, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size or not len(b):
            return 0
        end = min(self.pos + len(b), self.size) - 1
        r = self.client.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        if r.status_code != 206:
            raise OSError(f"no range support: HTTP {r.status_code}")
        b[: len(r.content)] = r.content
        self.pos += len(r.content)
        return len(r.content)


class Registry:
    def __init__(self, cache_dir: Path, offline: bool = False):
        self.cache_dir = Path(cache_dir)
        self.offline = offline
        self.n_requests = 0
        self._last = 0.0
        self._session = None
        self._ultra: dict[str, str] | None = None
        self._listed: set[str] = set()

    # -- transport ---------------------------------------------------------
    def get(self, url: str, headers: dict | None = None):
        import requests

        if self.offline:
            raise OfflineMiss(url)
        if self._session is None:
            self._session = requests.Session()
            self._session.headers["User-Agent"] = USER_AGENT
        err: Exception | None = None
        for attempt in range(MAX_TRIES):
            wait = self._last + MIN_INTERVAL - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.n_requests += 1
            try:
                r = self._session.get(url, headers=headers, timeout=60)
            except requests.RequestException as e:
                err = e
            else:
                if r.status_code != 429 and r.status_code < 500:
                    return r
                err = RuntimeError(f"HTTP {r.status_code}")
                try:
                    time.sleep(min(float(r.headers.get("Retry-After", 0)), 60))
                except ValueError:
                    pass
            time.sleep(min(2**attempt, 30))
        raise RuntimeError(f"giving up on {url}: {err}")

    def _write(self, path: Path, doc: dict) -> dict:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc))
        tmp.replace(path)
        return doc

    # -- project metadata --------------------------------------------------
    def project(self, name: str, version: str | None = None) -> dict:
        """Return ``{status, fetched_at, url, json}``; status is 200 or 404."""
        norm = normalize(name)
        if not SAFE_NAME.match(norm):
            raise ValueError(f"not a valid project name: {name!r}")
        fname = f"{norm}@{version}" if version else norm
        path = self.cache_dir / "pypi" / f"{fname}.json"
        if path.exists():
            return json.loads(path.read_text())
        url = f"https://pypi.org/pypi/{norm}/{version + '/' if version else ''}json"
        r = self.get(url)
        if r.status_code not in (200, 404):
            raise RuntimeError(f"unexpected HTTP {r.status_code} for {url}")
        body = r.json() if r.status_code == 200 else None
        return self._write(
            path, {"status": r.status_code, "fetched_at": _now(), "url": url, "json": body}
        )

    # -- all registered names ----------------------------------------------
    def is_listed(self, name: str) -> bool:
        """Is the name in PyPI's /simple/ index? True for registered projects with no releases,
        which the JSON API reports as 404."""
        self._load_index()
        return normalize(name) in self._listed

    def similar_registered(self, name: str) -> str | None:
        """Registered project whose PyPI-ultranormalised name equals ``name``'s, if any.

        PyPI refuses to create such a name (warehouse ``check_project_name``), so a 404 name
        with a hit is not claimable.
        """
        self._load_index()
        hit = self._ultra.get(ultranormalize(name))
        return hit if hit and hit != normalize(name) else None

    def _load_index(self) -> None:
        if self._ultra is None:
            path = self.cache_dir / "pypi" / "_simple_index.json"
            if not path.exists():
                r = self.get(
                    "https://pypi.org/simple/",
                    headers={"Accept": "application/vnd.pypi.simple.v1+json"},
                )
                r.raise_for_status()
                names = [p["name"] for p in r.json()["projects"]]
                self._write(path, {"fetched_at": _now(), "names": names})
            names = json.loads(path.read_text())["names"]
            self._ultra = {ultranormalize(n): normalize(n) for n in names}
            self._listed = {normalize(n) for n in names}

    # -- wheel contents ----------------------------------------------------
    def wheel_listing(self, name: str, version: str | None = None) -> dict | None:
        """Names in one wheel's central directory plus top_level.txt; None if no wheel."""
        norm = normalize(name)
        path = self.cache_dir / "wheels" / norm / f"listing{'@' + version if version else ''}.json"
        if path.exists():
            doc = json.loads(path.read_text())
            return doc if doc.get("wheel") else None
        meta = self.project(name, version)
        files = (meta["json"] or {}).get("urls", [])
        wheels = [f for f in files if f["packagetype"] == "bdist_wheel"]
        if not wheels:
            self._write(path, {"wheel": None, "fetched_at": _now()})
            return None
        wheels.sort(key=lambda f: ("manylinux" not in f["filename"], "any" not in f["filename"], f["size"]))
        w = wheels[0]
        if not w["url"].startswith("https://files.pythonhosted.org/"):
            raise RuntimeError(f"unexpected wheel host: {w['url']}")
        raw = io.BufferedReader(_RangeFile(self, w["url"], w["size"]), buffer_size=65536)
        with zipfile.ZipFile(raw) as z:
            names = z.namelist()
            top = [n for n in names if re.fullmatch(r"[^/]+\.dist-info/top_level\.txt", n)]
            top_txt = z.read(top[0]).decode("utf-8", "replace") if top else None
        return self._write(
            path,
            {"wheel": w["filename"], "url": w["url"], "fetched_at": _now(),
             "n_files": len(names), "names": names[:20000], "top_level_txt": top_txt},
        )


def top_level_modules(listing: dict) -> list[str]:
    """Importable top-level names in a wheel, from its file list (not top_level.txt alone)."""
    out = set()
    for n in listing["names"]:
        parts = n.split("/")
        if parts[0].endswith(".data"):
            if len(parts) > 2 and parts[1] in ("purelib", "platlib"):
                parts = parts[2:]
            else:
                continue
        if parts[0].endswith((".dist-info", ".libs", ".egg-info")) or not parts[-1]:
            continue
        is_code = parts[-1].endswith((".py", ".so", ".pyd", ".pyi"))
        if len(parts) == 1:
            if is_code:
                out.add(parts[0].split(".")[0])
        elif is_code and parts[0].isidentifier():
            out.add(parts[0])
    return sorted(out)
