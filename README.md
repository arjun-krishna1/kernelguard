# Phantom Kernels

A supply-chain audit of agent-written GPU kernel code, measured on GPU MODE's public
[KernelBot](https://github.com/gpu-mode/kernelbot) submission corpus
([`GPUMODE/kernelbot-data`](https://huggingface.co/datasets/GPUMODE/kernelbot-data)).

The question: when people and coding agents write GPU kernels, **which external things does the code
reach for, and who controls those names?** GPU software has no single registry. A working kernel
may depend on PyPI, a vendor index, a wheel attached to a GitHub release, and a git checkout baked
into the runner image, and the name you `import` is often not the name you install. That is the
setting in which package hallucination and dependency confusion are hardest to see.

This extends the method of *Importing Phantoms: Measuring LLM Package Hallucination Vulnerabilities*
(arXiv 2501.19012) from model outputs on generic prompts to a real corpus of 455,916 kernel
submissions.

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
