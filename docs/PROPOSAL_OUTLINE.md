# GPU MODE microgrant: proposal outline

Focus area: **Verification and security**. Apply at https://forms.gle/dQt16GnvxEzN21pG7.
The call asks for the proposal "in your own words", about half to one A4 page, covering the
problem, progress so far, and how much faster credits and mentorship would make you. This file is
an outline plus the numbers behind it. Rewrite it in your own voice before submitting.

## Working title

Phantom Kernels: who owns the names that agent-written GPU code installs?

## 1. Problem (2-3 sentences)

- When an agent's kernel fails with `ModuleNotFoundError`, the obvious repair is to install the
  name in the error. In GPU software that name is often not the package: the import name and the
  install name differ, the real code lives in a git checkout or a vendor index, and PyPI's
  same-named project can belong to anyone.
- My earlier paper, *Importing Phantoms* (arXiv 2501.19012), measured how often models invent
  package names on generic prompts. Nobody has measured it for GPU kernels, and nobody has
  measured the second half: how often an agent then *installs* the wrong name inside a runner.
- KernelBot is the right place to measure it: a public corpus of 455,916 submissions, most of
  them from automated loops, and a checker (KernelGuard) whose rules can be improved directly.

## 2. Progress so far (no credits used)

Corpus audit of `GPUMODE/kernelbot-data`, static analysis only, code and tables in the repo:

- 36% of submissions (163,981) and 55% of users (1,072 of 1,965) import a name whose PyPI
  project belongs to an unrelated third party. Two names carry it: `aiter` and `cutlass`.
- PyPI's `cutlass` was first uploaded on 2026-02-27, after 65,466 submissions already imported
  that name. The name was free through nearly four months of heavy use.
- 3,693 submissions from 104 users install packages at run time; 708 of them passed. Twelve
  run `pip install aiter`, which fetches the unrelated package; three of those passed.
- 2,393 more fetch code or binaries directly (clones, wheels, prebuilt `.so` files from
  personal repositories).
- KernelGuard's existing install rule flags 44.5% of the installing submissions and 0.6% of the
  fetch-only ones, with no false positive in a 3,000-submission control.
- Invented package names are rare in the stored corpus: 19 names in 38 submissions, none
  passed. Failed attempts are replaced, so the corpus undercounts them. Measuring the true rate
  needs model generations, which is what the credits are for.
- Checks: extractor compared with an independent pass on 14,174 submissions; 349 classifications
  re-judged by a second reviewer (315 agreed, 34 corrected); the KernelGuard result reproduced
  independently.
- Found along the way: several issues that are held back for the maintainers. Describe them in
  the application form itself (it goes to Mark), using the private notes; they are deliberately
  not in this repository.

## 3. What the credits pay for

**OpenRouter: hallucination and wrong-name rate on kernel prompts.**
- Prompts built from the real leaderboard task statements, with and without a failing-import
  traceback.
- Around 15-20 models, several samples each. Score every import and install with the resolver
  already built for the audit.
- Output: per-model rate of invented names and of real-but-wrong names, comparable with the
  11-model table in *Importing Phantoms*.

**Modal: does the agent install it?**
- Agent loops in sandboxes shaped like the KernelBot runner, with all package traffic going to a
  logging proxy that serves harmless empty packages. Nothing reaches a public registry.
- Output: install-on-error rate per model and per prompt style, and which names get asked for.

**Pace.** Without credits this is limited to a few free or small models run by hand, which is
months of evenings. With credits both experiments fit in roughly three to four weeks. (Sizes
and durations here are planning estimates; adjust to what you can commit to.)

## 4. What mentorship would change

- Which runner images and network policies are actually deployed, so the sandbox matches reality.
- Where a fix belongs: a KernelGuard rule, an allowlist baked into the runner image, or the
  runner's outbound network policy.
- How to hand over the withheld findings.

## 5. Deliverables

1. A pull request to KernelGuard extending the install rule and adding fetch rules, with the
   corpus as the regression set.
2. An import-name to package-name allowlist for the runner images.
3. A short write-up and dataset of results, and the talk at the first milestone.
4. Private notes to the maintainers before anything sensitive is public.

## 6. Why me (1-2 sentences)

First author of *Importing Phantoms*; work on LLM supply-chain and agent security. The audit
above is the same method applied to GPU MODE's own data.

## Before you submit

- Decide whether the repository link in the application is public. It is safe to publish as it
  stands (no unregistered names, no credential, no description of what the checker misses), but
  the private notes should reach the maintainers first.
- The call asks teams to organise in a public GPU MODE channel; say whether you are applying alone.
