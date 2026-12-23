# Findings: corpus audit

Corpus: `GPUMODE/kernelbot-data`, seven competition exports downloaded 2026-12-23.
455,916 unique submissions (by SHA-256 of the text) from 1,965 users, 29 leaderboards,
April 2025 to July 2026, 21.5 GB of source. 80 accounts submitted 1,000 or more distinct files
each and account for 69% of the corpus, which is what sustained automated submission looks like.

Everything below is static analysis of submission text. A command that appears in live code was
not necessarily reached, and the dataset does not record what the runner's network allowed.

## 1. What the code refers to

5.3 million references were extracted (`extract.py`):

| Kind | References | Distinct names |
| --- | --- | --- |
| Python imports | 3,081,025 | 705 |
| C/C++ includes in embedded kernel source | 1,824,508 | 1,418 |
| Native library loads (`ctypes`, `dlopen`, `-l` flags) | 250,256 | 763 |
| URLs | 55,038 | 72 hosts |
| Capability use (`subprocess`, sockets, `exec`, ...) | 48,619 | 12 |
| Dynamic imports (`importlib`, `__import__`) | 23,089 | 198 |
| Install requirements (`pip`, `conda`, `apt`) | 11,718 | 101 |
| Fetch commands (`git clone`, `wget`, `curl`) | 2,190 | 58 |
| Direct wheel / VCS requirements | 320 | 19 |
| Non-default package indexes | 42 | 5 hosts |

## 2. The import name is usually not the install name

Each import and install name was classified against PyPI and against what the runner images
provide (`resolve.py`). Headline counts are in `headline.csv`; per competition in
`per_competition.csv`.

| Measure | Submissions | Users |
| --- | --- | --- |
| Imports a name whose same-named PyPI project is an **unrelated third party's** | 163,981 (36.0%) | 1,072 (54.6%) |
| Imports a name that is only a **reserved or stub** project on PyPI | 11,940 (2.6%) | 237 (12.1%) |
| Imports a name with **no PyPI project at all** | 3,051 (0.67%) | 168 (8.6%) |

The first row is two names (`registered_name_collisions.csv`):

- `aiter` — 93,326 submissions, 737 users. The code means AMD's ROCm/aiter, which the runner
  provides from a git checkout. `aiter` on PyPI is an unrelated async-iterator package from 2019.
- `cutlass` — 70,401 submissions, 365 users. The code means NVIDIA's CuTe DSL, distributed as
  `nvidia-cutlass-dsl`. `cutlass` on PyPI is a statistics package first uploaded on 2026-02-27,
  after 65,466 of those submissions were made. Its description says it is not NVIDIA's library;
  nothing suggests bad intent. It does show that the name was free for nearly four months of
  heavy use (November 2025 to February 2026).

So for more than half of all users, the natural repair for `ModuleNotFoundError` — install the
name in the error message — fetches someone else's code.

## 3. That repair does get written

Submissions that install or fetch at run time, in live code:

| Measure | Submissions | Users | Passed |
| --- | --- | --- | --- |
| Any `pip` / `conda` / `apt` install | 3,693 | 104 | 708 |
| ... with an unpinned requirement | 1,537 | 77 | 171 |
| `git clone` / `wget` / `curl` / direct wheel URL | 2,393 | 36 | 211 |
| Installs a colliding or placeholder name | 22 | 13 | 5 |
| Installs a name that does not exist on PyPI | 6 | 5 | 0 |
| Installs from a non-PyPI index | 38 | 8 | 3 |
| Loads a library from `/tmp`, `/dev/shm` or `/proc/self/fd` | 3,659 | 60 | 307 |

Twelve submissions from seven users run `pip install aiter`. Four of the fifteen call sites sit
in an `ImportError` handler for the same name ("try the import, on failure install it"), and at
least one uses `--upgrade`. Three of the twelve submissions passed.

Registered packages installed most often are in `runtime_installs_registered.csv`; hosts fetched
from are in `fetch_hosts.csv`.

What the direct downloads fetch, counted over all submissions with the command in live code
(accounts are not named here):

| Source | Submissions | Users | Passed |
| --- | --- | --- | --- |
| `git clone` of NVIDIA's cutlass repository | 1,528 | 8 | 32 |
| Prebuilt `.so` binaries from the releases of two personal GitHub accounts | 408 | 2 | 16 |
| A profiler `.so` from a branch URL of an official ROCm repository | 399 | 1 | 6 |
| Wheels fetched by URL from PyPI's file host | 241 | 1 | 152 |
| `git clone` of a personal fork in place of upstream (four forks, summed) | 145 | not counted | not counted |
| Wheels from an anonymous file host | 52 | 1 | 0 |

The prebuilt binaries are native code that the runner loads without review. A text search found
no checksum near those download URLs; that search was not a line-by-line read. Branch URLs and
unpinned clones can change after a submission is written.

## 4. Where the unregistered names come from

An independent reviewer read the context of 179 unregistered import names
(`unregistered_import_origins.csv`; names withheld):

| Origin | Names | Submissions | Users |
| --- | --- | --- | --- |
| Import name of a real distribution with a different name | 15 | 1,684 | 40 |
| Module of the runner image or harness, not on PyPI | 3 | 976 | 29 |
| Author's own file, not shipped with the submission | 50 | 182 | 47 |
| Module that exists only inside a git checkout | 16 | 138 | 31 |
| Native library name used as a Python module | 14 | 116 | 42 |
| Written by the submission itself | 9 | 86 | 13 |
| Guess inside an availability probe | 25 | 43 | 26 |
| **Probable hallucination** | 19 | 38 | 17 |

Outright invention is rare here: 19 names in 38 submissions, 21 of them imported unguarded, and
none of the 38 passed. Selection explains part of that, since a submission with an invented
import fails and is replaced. The much larger exposure is real modules whose install name is
different, missing, or owned by someone else.

## 5. What the existing checker sees

KernelBot runs [KernelGuard](https://github.com/gpu-mode/kernelguard), a static checker, on a
submission before any runner starts. KernelGuard has one rule about package installs
(`RUNTIME_PACKAGE_INSTALL`). The public KernelGuard (commit 6797d26, v0.3.2, default profile) was
run offline over four sets of submissions (`scripts/kernelguard_coverage.py`,
`kernelguard_coverage.csv`):

| Set | Submissions | Install rule fires | Filtered by any rule |
| --- | --- | --- | --- |
| A. Installs a package in live code | 3,694 | 1,644 (44.5%) | 1,696 (45.9%) |
| B. Fetches code or binaries, no install | 3,999 | 25 (0.6%) | 40 (1.0%) |
| D. Other outbound calls (request with a body, socket connect) | 1,123 | 0 | 0 |
| C. Random control, none of the above | 3,000 | 0 | 70 (2.3%) |

- The rule has no false positive in the control sample. Run alone over the whole corpus it fires
  on 1,810 submissions, 166 of them outside set A; 103 of those match only commented-out text
  (found by script, 11 read by a reviewer).
- Coverage of set A changes sharply with time (`kernelguard_installs_by_month.csv`): 981 of 983
  in January and February 2026, 27 of 856 in July 2026. The way installs are written changed;
  the rule did not.
- After KernelBot pinned the KernelGuard release that contains this rule (2026-06-22), no
  submission the rule flags has status `succeeded`, and 443 `succeeded` rows contain an install
  the rule does not flag.
- No rule covers set B or D: downloads, clones, libraries loaded from writable paths, or data
  sent out are outside what KernelGuard checks today.

This measures the public rule text on stored submissions. It does not show what the deployed
service was configured to do on a given day, and submissions rejected before storage between
April and June 2026 are missing from the dataset. Which forms of install the rule does not
match is in the private notes for the maintainers, not here.

## How this was checked

- **Extractor.** An independent pass (`scripts/verify_extract.py`: `ast.walk` plus three plain
  regexes) over a 14,174-submission hash-prefix sample. Imports were identical on all 14,106
  parseable files. No URL host and no native-load call site was missed. Of nine install
  disagreements, all nine were the extractor being right.
- **Registry facts.** Existence is read from PyPI's simple index, because the JSON endpoint
  answers "not found" for reserved names with no files. A reviewer re-queried all 303 names it
  examined and every one matched.
- **KernelGuard run.** The rule's pattern was re-applied independently to all 11,816 analysed
  submissions: it reproduces 1,641 of the 1,644 flags in set A and all 25 in set B, with no extra
  hits; the remaining 3 come from the rule's second, syntax-tree clause. KernelGuard only parses
  text; an audit hook that blocks execution, imports, file, process and network events was armed
  in every worker and blocked nothing.
- **Classification.** A reviewer re-judged 349 rows (`audit_agreement.csv`): all collision,
  placeholder and unresolved rows, every unregistered name used twice or more, and random samples
  of the rest. Agreement was 315 of 349. The 34 corrections are applied in `analyze.py`.

## Known limits

- 5,064 submissions embed Python inside string literals; imports in those are not extracted.
- About 2,075 submissions decode and `exec` a compressed blob; its contents are not analysed.
- Dynamic-import names resolved through loops can be wrong; one such submission was found and
  removed. Two extractor false positives in install commands were also removed.
- `real` import rows were only sampled (19 of 25 correct), and the reviewer found further
  doubtful rows outside the sample. This affects tens of submissions, not the figures above.
- "Provided by the runner" means present in at least one runner image in the KernelBot
  repository's history, not necessarily the image a given submission ran on.
- Registration dates are the earliest file PyPI lists today. A project can have existed earlier
  with files since removed; that is the case for `hip`, so it is left out of the timing argument.
- User counts are upper bounds: one export appears to use a different user-ID scheme.
