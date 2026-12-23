# Phantom Kernels

Software supply-chain auditing and verification for AI-driven GPU kernel development.

Agents now write, run and resubmit GPU kernels in unattended loops. This project asks what that
code pulls onto the machine it runs on, and who controls each source. It starts from GPU MODE's
public [KernelBot](https://github.com/gpu-mode/kernelbot) corpus
([`GPUMODE/kernelbot-data`](https://huggingface.co/datasets/GPUMODE/kernelbot-data)): 455,916
unique submissions from 1,965 users, 69% of them from 80 accounts that each submitted 1,000 or
more files. Every submission was analysed as text; none was run.

## What the audit found

Most submissions depend only on well-known packages the runner already provides. The exposure is
in the rest:

- **About 4,000 submissions download code or binaries directly at run time**, with `git clone`,
  `wget`, `curl` or a Python HTTP call. [KernelGuard](https://github.com/gpu-mode/kernelguard),
  the checker that screens submissions, flags 25 of them.
- **408 load prebuilt binaries from two personal GitHub accounts**, with no checksum that a text
  search could find. 52 install wheels from an anonymous file host. 145 clone a personal fork in
  place of the official repository. Whoever controls one of those accounts, or takes it over,
  decides what runs on the GPU runner.
- **3,693 submissions run `pip install` at run time.** KernelGuard's install rule flags 44.5% of
  them. Twelve install `aiter`, which on PyPI is an unrelated person's package and not the AMD
  library the code imports.
- **More than half of users import a name that someone else owns on PyPI** (`aiter`, `cutlass`).
  `cutlass` was unregistered while 65,466 submissions imported it.
- **Invented package names are rare** in the stored corpus: 19 names in 38 submissions. The
  problem here is real libraries with confusing or unofficial sources, not hallucination.

Numbers, method and limits are in [`results/FINDINGS.md`](results/FINDINGS.md). Counts describe
what the code says; the dataset does not record whether a download completed or what the runner's
network allowed.

## What comes next

The corpus only shows what people chose to submit. The next step is to measure the behaviour
directly:

1. Have a range of models complete GPU MODE tasks and record which external dependencies they
   reach for: packages, indexes, repositories and binaries, and which of those could be
   compromised.
2. Run the same loops in sandboxes shaped like the KernelBot runner, behind a logging proxy that
   serves only empty packages, to see how often an agent installs or downloads the wrong thing.
3. Turn the results into checks that can be reused: stronger install and download rules for
   KernelGuard, and an import-to-package allowlist for runner images.

The method follows *Importing Phantoms: Measuring LLM Package Hallucination Vulnerabilities*
(arXiv 2501.19012), moved from generic prompts to GPU kernel code.

## What is here

| Path | What |
| --- | --- |
| `docs/SCHEMA.md` | Table definitions and the classification taxonomy |
| `src/phantom_kernels/build_corpus.py` | Normalises the dataset's seven exports into one deduplicated corpus |
| `src/phantom_kernels/extract.py` | Static extractor: imports, install commands, indexes, URLs, fetches, native library loads, C includes |
| `src/phantom_kernels/aggregate.py` | Unique (kind, name) list for classification |
| `src/phantom_kernels/resolve*.py` | Classifies each name against PyPI and against what the runner images provide |
| `src/phantom_kernels/analyze.py` | Result tables |
| `scripts/verify_extract.py` | Independent differential check of the extractor |
| `scripts/kernelguard_coverage.py` | Runs the public KernelGuard over submissions that install or fetch at run time |
| `results/` | Aggregate tables (see `results/FINDINGS.md`) |

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install pyarrow pandas duckdb requests packaging pytest
bash logs/download.sh                                   # ~10 GB from Hugging Face into data/raw
.venv/bin/python -I src/phantom_kernels/build_corpus.py
.venv/bin/python -I src/phantom_kernels/extract.py --input data/corpus/code.parquet \
    --out data/refs/refs.parquet --stats data/refs/extract_stats.json --workers 4   # ~20 min
.venv/bin/python -I src/phantom_kernels/aggregate.py
.venv/bin/python -I src/phantom_kernels/resolve.py --names data/refs/names.parquet \
    --out data/resolved/names_classified.parquet
.venv/bin/python -I src/phantom_kernels/analyze.py
.venv/bin/python -m pytest -q tests
```

## Safety rules this project follows

- Submission text is untrusted. It is parsed as text and never executed, imported or compiled.
- No package under investigation is ever installed. Registry state is read from PyPI's index only.
- Names that are **not registered** anywhere are not published here. A list of plausible,
  unregistered package names is a to-do list for a squatter, so it stays out of the repository
  until the affected projects have had the chance to reserve them. Tables in `results/` give
  counts for those names, and names only for packages that already exist on PyPI.
- The dataset itself is not redistributed (see its licence).

## Data and licence

The corpus is `GPUMODE/kernelbot-data`, released under the June 9 Researcher Reciprocity License.
Cite the KernelBot paper (Zhang, Sirovatka, Schultheis, Horowitz, Saroufim; CODEML @ ICML 2025)
when using it.
