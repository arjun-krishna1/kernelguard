"""Build ``runner_env.json``: what each GPU MODE runner image provides, and from where.

    .venv/bin/python src/phantom_kernels/resolve_build_env.py --kernelbot <clone> --reference-kernels <clone>

The install lists below are transcribed from the public kernelbot repository.  Each entry names
a needle that must occur on a line of the cited file at the cited commit, so a wrong citation
fails the build instead of being written.  Import names come from the wheel's file list on PyPI
(``import_names_basis: wheel_listing``) unless given by hand, in which case the basis says why.
Both clones need full history (``git fetch --unshallow``).  Metadata access only.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from packaging.requirements import Requirement
from resolve_registry import Registry, normalize, top_level_modules

HERE = Path(__file__).resolve().parent
TORCH_IDX = "vendor_index:download.pytorch.org"
MODAL_OLD = "src/discord-cluster-manager/modal_runner.py"
MODAL = "src/runners/modal_runner.py"
AMD = "docker/amd-docker.Dockerfile"
HELION = "docker/helion.Dockerfile"
CONSTS = "src/libkernelbot/consts.py"

# Import names established from the provider's own source tree rather than a PyPI wheel.
AITER_TREE = "setup.py packages= at the pinned commit; `setup.py develop` puts the repo root on sys.path"
HAND_IMPORTS = {
    "nvidia-cutlass-dsl": (["cutlass", "nvidia_cutlass_dsl"], "wheel listing of 4.3.5 (cutlass exposed via .pth); newer releases ship the same through nvidia-cutlass-dsl-libs-base"),
    "flash-attn": (["flash_attn"], "project README; sdist only"),
    "causal-conv1d": (["causal_conv1d"], "project README; sdist only"),
    "nvtriton": (["triton"], "helion.Dockerfile comment: 'replaces upstream triton'"),
    "pytorch-triton-rocm": (["triton"], "PyTorch's ROCm build of triton; vendor wheel not inspectable (host blocked)"),
    "cupy": (["cupy", "cupyx"], "project README; sdist only"),
    "rocm-origami": (["origami"], "tritonBLAS include/tritonblas/origami.py; sdist only"),
}


def E(dist, spec="", source="pypi", needle=None, extras=(), imports=None, basis=None, note="", meta=None):
    return dict(dist=dist, spec=spec, source=source, needle=needle or f"{dist}{spec}", extras=list(extras),
                imports=imports, basis=basis, note=note, meta=meta)


BASE_2025 = [E("ninja", "~=1.11"), E("wheel", "~=0.45"), E("requests", "~=2.32.4"),
             E("packaging", "~=25.0"), E("numpy", "~=2.3")]
TEST = [E("pytest", needle='"pytest"'), E("PyYAML", needle='"PyYAML"')]
CUDA12 = [E("nvidia-cupynumeric", "~=25.3"), E("nvidia-cutlass-dsl", "~=4.0"),
          E("cuda-core", "~=0.3", needle='"cuda-core[cu12]~=0.3"', extras=["cu12"]),
          E("cuda-python", "==12.8", needle='"cuda-python[all]==12.8"', extras=["all"])]
CUDA13 = [E("nvidia-cupynumeric", "~=25.3"),
          E("cuda-core", needle='"cuda-core[cu13]"', extras=["cu13"]),
          E("cuda-python", "==13.0", needle='"cuda-python[all]==13.0"', extras=["all"], meta="13.0.0")]
JAX = [E("jax", "==0.5.3", needle='"jax[cuda12]==0.5.3"', extras=["cuda12"], meta="0.5.3"), E("jax2torch", "==0.0.7")]
CUTLASS_HDR = lambda tag: E("cutlass-headers", f"@{tag}", f"git_checkout:NVIDIA/cutlass@{tag}",  # noqa: E731
                            f"--branch {tag} https://github.com/NVIDIA/cutlass.git", imports=[],
                            basis="C++ headers cloned to /opt/cutlass, not on sys.path")


def torch_trio(t, v, a, idx=TORCH_IDX, meta=None):
    return [E("torch", t, idx, f'"torch{t}"', meta=meta), E("torchvision", v, idx, f'"torchvision{v}"'),
            E("torchaudio", a, idx, f'"torchaudio{a}"')]


def aiter(commit, dist, *extra_mods):
    return E(dist, f"@{commit[:12]}", f"git_checkout:ROCm/aiter@{commit}", f"git checkout {commit}",
             imports=["aiter", "aiter_meta", "op_tests", "gradlib", *extra_mods], basis=AITER_TREE,
             note="setup.py develop install from a git clone; distribution name in setup.py is " + dist)


CONTAINER_NOTE = "Image contents beyond the repo's install steps are not published in the kernelbot repo."

IMAGES = [
    dict(id="modal_cuda_2025_02", flavour="modal", active=["2025-02-24", "2025-06-24"], commit="4b8f0a6", file=MODAL_OLD, python="3.11",
         dists=[E(d, needle=f'        "{d}"', **k) for d, k in [
             ("ninja", {}), ("packaging", {}), ("wheel", {}), ("torch", {}), ("numpy", {}), ("triton", {}),
             ("jax2torch", {}), ("tinygrad", {})]]
         + [E("jax", needle='"jax[cuda12]"', extras=["cuda12"]),
            E("thunderkittens-headers", source="git_checkout:HazyResearch/ThunderKittens@HEAD",
              needle='"git clone https://github.com/HazyResearch/ThunderKittens.git"', imports=[],
              basis="C++ headers cloned to /ThunderKittens; `python setup.py install` is commented out")]),
    dict(id="modal_cuda_2025_06", flavour="modal", active=["2025-06-24", "2025-08-25"], commit="41c751c", file=MODAL_OLD, python="3.12",
         dists=BASE_2025 + torch_trio("~=2.7", "~=0.22", "~=2.7") + JAX + [E("tinygrad", "~=0.10")] + CUDA12),
    dict(id="modal_cuda_2025_08", flavour="modal", active=["2025-08-25", "2026-01-17"], commit="9cd5739", file=MODAL, python="3.12, then 3.13 from 2025-11-10",
         dists=BASE_2025 + TEST + torch_trio(">=2.7.0,<2.8.0", "~=0.22", ">=2.7.0,<2.8.0") + JAX + [E("tinygrad", "~=0.10")] + CUDA12),
    dict(id="modal_cuda_2026_01", flavour="modal", active=["2026-01-17", "2026-04-03"], commit="9d37d55", file=MODAL, python="3.13",
         dists=BASE_2025 + TEST + torch_trio("==2.9.1", "", "", meta="2.9.1")
         + [E("tinygrad", "~=0.10"), E("helion", needle='"helion"', note="from 2026-02-09"), E("nvidia-cutlass-dsl", "==4.3.5", meta="4.3.5")] + CUDA13 + [CUTLASS_HDR("v4.3.5")]),
    dict(id="modal_cuda_2026_04", flavour="modal", active=["2026-04-03", "2026-06-12"], commit="35ee746", file=MODAL, python="3.13",
         dists=BASE_2025 + TEST + [E("torch", "==2.11.0", TORCH_IDX, meta="2.11.0"), E("tinygrad", "~=0.10"), E("helion", needle='"helion"'),
                                   E("nvidia-cutlass-dsl", "==4.3.5", meta="4.3.5")] + CUDA13 + [CUTLASS_HDR("v4.3.5")]),
    dict(id="modal_cuda_2026_06", flavour="modal", active=["2026-06-12", "2026-07-06"], commit="5a34ce2", file=MODAL, python="3.13",
         dists=BASE_2025 + TEST + [E("torch", "==2.12.0", meta="2.12.0"), E("tinygrad", "~=0.10"), E("helion", needle='"helion"'),
                                   E("nvidia-cutlass-dsl", "==4.5.2", meta="4.5.2"),
                                   E("cuda-tile", "==1.4.0", needle='"cuda-tile[tileiras]==1.4.0"', extras=["tileiras"], meta="1.4.0", note="from 2026-06-30")]
         + CUDA13 + [CUTLASS_HDR("v4.5.1")]),
    dict(id="modal_cuda_current", flavour="modal", active=["2026-07-06", None], commit="b4ac612", file=MODAL, python="3.13",
         dists=BASE_2025 + TEST + [
             E("torch", "==2.12.0", meta="2.12.0"), E("tinygrad", "~=0.10"), E("helion", needle='"helion"'),
             E("max", "==26.7.0", meta="26.7.0", note="from 2026-11-23"),
             E("mojo-compiler", needle="mojo.importer\"'", note="from 2026-11-23; reached through max -> max-core -> mojo-compiler"), E("nvidia-cutlass-dsl", "==4.5.2", meta="4.5.2")]
         + CUDA13[1:] + [
             E("cuda-tile", "==1.4.0", meta="1.4.0"),
             E("nvmath-python", "==0.9.0", needle='"nvmath-python[cu13-dx]==0.9.0"', extras=["cu13-dx"], meta="0.9.0"),
             E("nvidia-libmathdx-cu13", "==0.3.2.6"),
             E("cuda-toolkit", "==13.0.2", needle='"cuda-toolkit[cccl,nvrtc]==13.0.2"', extras=["cccl", "nvrtc"], meta="13.0.2"),
             CUTLASS_HDR("v4.5.2"),
             E("cublasdx-headers", source="vendor_index:developer.download.nvidia.com", needle="mathdx_url = (", imports=[], basis="C++ headers in /opt/mathdx")]),
    dict(id="amd_docker_2025_03", flavour="amd_docker", active=["2025-03-17", "2025-04-24"], commit="6d8e38d", file=AMD, python="3.10",
         dists=[E("torch", source=TORCH_IDX, needle="pip install torch --index-url")]
         + [E(d, needle=f"    {d}") for d in ("ninja", "numpy", "packaging", "wheel", "triton", "tinygrad")]),
    dict(id="amd_docker_2025_04", flavour="amd_docker", active=["2025-04-24", "2026-03-03"], commit="181bdad", file=AMD, python="3.10",
         dists=[E("torch", "==2.10.0.dev20250916+rocm6.3", TORCH_IDX, note="unpinned nightly rocm6.3 before 2025-09-18"),
                E("pytorch-triton-rocm", source=TORCH_IDX, needle="pytorch-triton-rocm --index-url"),
                aiter("1d88633958236e942cba3c283864282f7af3ebc5", "aiter", "op_benchmarks"),
                E("iris", source="git_checkout:ROCm/iris@HEAD", needle="git+https://github.com/ROCm/iris.git", imports=["iris"],
                  basis="pyproject.toml packages.find include=iris*", note="from 2025-09-13; not pinned"),
                E("tritonblas", source="git_checkout:ROCm/tritonBLAS", needle="git+https://github.com/ROCm/iris.git", imports=["tritonblas"],
                  basis="dependency of ROCm/iris pyproject.toml", note="transitive of iris only in later iris commits (absent 2025-09-15, present 2026-03-01); presence depends on image rebuild date")]
         + [E(d, needle=f"    {d}") for d in ("ninja", "numpy", "packaging", "wheel", "tinygrad")]
         + [E("rocm", source="apt", needle="apt install -y rocm", imports=[], basis="system libraries; Python modules under /opt/rocm not established")]),
    dict(id="amd_docker_current", flavour="amd_docker", active=["2026-03-03", None], commit="b4ac612", file=AMD, python="3.12 (Ubuntu noble)",
         dists=[E("torch", "==2.10.0+rocm7.1", TORCH_IDX, meta="2.10.0"),
                E("pytorch-triton-rocm", source=TORCH_IDX, needle="torch==2.10.0+rocm7.1",
                  note="not named in the Dockerfile; ROCm torch wheels depend on a vendor triton build whose exact dist name could not be checked (host blocked)"),
                aiter("f3be04a12a0cfd6b5e2c7a94edc774f1bc24460d", "amd-aiter"),
                E("rocm", source="apt", needle="apt install -y rocm", imports=[], basis="system libraries; Python modules under /opt/rocm not established")]
         + [E(d, needle=f"    {d}") for d in ("ninja", "numpy", "packaging", "wheel")]),
    dict(id="helion_docker_current", flavour="helion_docker", active=["2026-02-26", None], commit="b4ac612", file=HELION, python="3.13",
         dists=[E("uv", needle="--no-cache-dir uv"), E("ninja", "~=1.11"), E("wheel", "~=0.45"), E("packaging", "~=25.0"), E("numpy", "~=2.3"),
                E("torch", source=TORCH_IDX, needle="    torch \\"),
                E("nvtriton", "==3.6.0", "github_release:triton-lang/Triton-to-tile-IR", "nvtriton-3.6.0-cp313", note="from 2026-03-11"),
                E("helion", needle="--system helion"),
                E("flash-linear-attention", needle="--system flash-linear-attention", note="from 2026-03-03"),
                E("causal-conv1d", needle="--no-build-isolation causal-conv1d", note="from 2026-03-03")]
         + [E(d, needle=f"    {d}") for d in ("PyGithub", "aiohttp", "python-dotenv", "requests", "PyYAML")]),
    dict(id="github_nvidia_requirements", flavour="github_nvidia", active=["2025-02-14", None], commit="b4ac612", file=CONSTS, python="unknown",
         note="NVIDIA_REQUIREMENTS is passed to the workflow, but the current nvidia_workflow.yml does not install it. " + CONTAINER_NOTE,
         dists=[E(d, needle=re.compile(rf"^{d}$")) for d in ("numpy", "torch", "setuptools", "ninja", "triton")]),
    dict(id="github_amd_requirements", flavour="github_amd", active=["2025-02-20", None], commit="b4ac612", file=CONSTS, python="unknown",
         note="AMD_REQUIREMENTS is passed to the workflow, but the current amd_workflow.yml does not install it; jobs run in the AMD docker image.",
         dists=[E(d, source=TORCH_IDX, needle=re.compile(rf"^{d}$")) for d in ("torch", "numpy")]),
    dict(id="github_amd_requirements_2025_02", flavour="github_amd", active=["2025-02-14", "2025-02-20"], commit="c49897d", file="src/discord-cluster-manager/consts.py", python="unknown",
         dists=[E("pytorch-triton-rocm", "==3.1.0+cf34004b8a", TORCH_IDX), E("torch", "==2.6.0.dev20241023+rocm6.2", TORCH_IDX)]),
    dict(id="github_runner_harness_deps", flavour="github_all", active=["2025-01-15", None], commit="b4ac612", file="pyproject.toml", python=">=3.11",
         note="`pip install -e .` in nvidia_workflow.yml, amd_workflow.yml and helion_workflow.yml adds the bot's own dependencies to the environment submissions run in.",
         dists=[E(d, needle=f'"{d}') for d in ("PyGithub", "aiohttp", "discord.py", "audioop-lts", "python-dotenv", "requests", "modal", "psycopg2-binary",
                                              "yoyo-migrations", "better_profanity", "PyYAML", "uvicorn", "jinja2", "huggingface-hub", "pyarrow", "kernelguard")]
         + [E("fastapi", needle='"fastapi[all]"', extras=["all"])]),
    dict(id="github_nvidia_model_workflow", runs_kernel_submissions=False, flavour="github_nvidia_model", active=["2026-02-10", None], commit="b4ac612", file=".github/workflows/nvidia_model_workflow.yml", python="3.10",
         note="Benchmarks vLLM forks rather than single-file kernels; vllm is installed for its dependencies, then uninstalled and replaced by the entrant's fork.",
         dists=[E("torch", "==2.9.1", TORCH_IDX, meta="2.9.1"), E("vllm", needle="uv pip install vllm")]),
]
AITER_REQS = {  # requirements.txt of ROCm/aiter at the two pinned commits
    "amd_docker_2025_04": ("1d88633958236e942cba3c283864282f7af3ebc5", ["pandas<=2.0.3", "pytest", "numpy<2.0.0", "psutil", "einops", "pybind11"]),
    "amd_docker_current": ("f3be04a12a0cfd6b5e2c7a94edc774f1bc24460d", ["pandas", "pytest", "psutil", "matplotlib", "pyyaml", "einops", "pybind11>=3.0.1", "ninja", "flydsl==0.0.1.dev95158637"]),
}
# Python scripts inside the pinned aiter checkout that submissions import after adding their directory to sys.path.
AITER_SCRIPTS = {
    "gen_instances": "csrc/ck_tile_gemm_moe_2stages/gen_instances.py",
    "moe_cktile2stages_common": "csrc/ck_tile_gemm_moe_2stages/moe_cktile2stages_common.py",
    "gemm_moe_ck2stages_common": "csrc/ck_gemm_moe_2stages_codegen/gemm_moe_ck2stages_common.py",
    "fused_gemm_afp4wfp4_a16w16": "aiter/ops/triton/gemm/fused/fused_gemm_afp4wfp4_a16w16.py",
    "fp4_utils": "aiter/utility/fp4_utils.py",
}


def show(repo: Path, commit: str, path: str) -> list[str]:
    return subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{path}"], check=True, capture_output=True, text=True).stdout.splitlines()


def find_line(lines, needle, where):
    for i, line in enumerate(lines, 1):
        if line.lstrip().startswith("#"):
            continue
        if needle.search(line) if isinstance(needle, re.Pattern) else needle in line:
            return i
    raise SystemExit(f"{where}: no line matches {needle!r}")


def imports_of(R: Registry, dist: str, version: str | None = None):
    if normalize(dist) in HAND_IMPORTS:
        return HAND_IMPORTS[normalize(dist)]
    if R.project(dist, version)["status"] != 200:
        return [], "not on PyPI"
    listing = R.wheel_listing(dist, version)
    if not listing:
        return [], "sdist only; import names not established"
    mods = set(top_level_modules(listing))
    if any(n.endswith(".pth") and "/" not in n for n in listing["names"]):
        # e.g. nvidia-cutlass-dsl exposes `cutlass` from inside its own directory via a .pth file
        for n in listing["names"]:
            p = n.split("/")
            if len(p) >= 3 and p[-1] == "__init__.py" and p[-2] == "cutlass":
                mods.add("cutlass")
    return sorted(mods), "wheel_listing"


def direct_deps(R: Registry, dist: str, version: str | None, extras):
    doc = R.project(dist, version)
    if doc["status"] != 200:
        return []
    env = {"sys_platform": "linux", "platform_system": "Linux", "platform_machine": "x86_64", "python_version": "3.13",
           "python_full_version": "3.13.0", "os_name": "posix", "implementation_name": "cpython", "platform_python_implementation": "CPython"}
    out = []
    for r in doc["json"]["info"]["requires_dist"] or []:
        q = Requirement(r)
        if q.marker is None or any(q.marker.evaluate({**env, "extra": e}) for e in ["", *extras]):
            out.append(q)
    return out


def build(kernelbot: Path, refk: Path, R: Registry) -> dict:
    images = []
    for im in IMAGES:
        lines = show(kernelbot, im["commit"], im["file"])
        entries, seen = [], set()
        for d in im["dists"]:
            ln = find_line(lines, d["needle"], im["id"] + "/" + d["dist"])
            if d["imports"] is not None:
                mods, basis = d["imports"], d["basis"]
            else:
                mods, basis = imports_of(R, d["dist"], d["meta"])
            entries.append({"dist": d["dist"], "spec": d["spec"], "source": d["source"], "imports": mods, "import_names_basis": basis,
                            "transitive_of": None, "note": d["note"], "source_ref": f"kernelbot@{im['commit']}:{im['file']}:{ln}"})
            seen.add(normalize(d["dist"]))
        if im["id"] in AITER_REQS:
            commit, reqs = AITER_REQS[im["id"]]
            for r in reqs:
                q = Requirement(r)
                if normalize(q.name) in seen:
                    continue
                pin = str(q.specifier)[2:] if str(q.specifier).startswith("==") else None
                mods, basis = imports_of(R, q.name, pin)
                entries.append({"dist": q.name, "spec": str(q.specifier), "source": "pypi", "imports": mods, "import_names_basis": basis,
                                "transitive_of": "aiter", "note": "pip install -r requirements.txt", "source_ref": f"ROCm/aiter@{commit}:requirements.txt"})
                seen.add(normalize(q.name))
        for d in im["dists"]:
            src_ok = d["source"] == "pypi" or d["source"] == TORCH_IDX
            if not src_ok:
                continue
            rocm = "rocm" in d["spec"] or im["flavour"] in ("amd_docker", "github_amd")
            for q in direct_deps(R, d["dist"], d["meta"], d["extras"]):
                n = normalize(q.name)
                if n in seen or (rocm and re.match(r"nvidia-|cuda-|triton$", n)):
                    continue
                seen.add(n)
                mods, basis = imports_of(R, n)
                entries.append({"dist": q.name, "spec": str(q.specifier), "source": "pypi", "imports": mods, "import_names_basis": basis,
                                "transitive_of": d["dist"], "note": "" if d["meta"] else "from the parent's latest PyPI metadata, not the version installed at the time",
                                "source_ref": f"https://pypi.org/pypi/{normalize(d['dist'])}/{d['meta'] + '/' if d['meta'] else ''}json requires_dist"})
        for boot in ("pip", "setuptools"):
            if boot not in seen:
                entries.append({"dist": boot, "spec": "", "source": "image_base", "imports": ["pip"] if boot == "pip" else ["setuptools", "pkg_resources"],
                                "import_names_basis": "assumed: ships with the Python install or pulled in by torch", "transitive_of": None,
                                "note": "setuptools>=82 no longer ships pkg_resources", "source_ref": f"kernelbot@{im['commit']}:{im['file']}"})
        images.append({k: im.get(k, "") for k in ("id", "flavour", "active", "commit", "file", "python", "note")}
                      | {"runs_kernel_submissions": im.get("runs_kernel_submissions", True), "dists": entries})

    # Harness-local modules: every file name any problem ever placed next to submission.py.
    log = subprocess.run(["git", "-C", str(refk), "log", "--all", "-p", "--no-color", "--format=", "--", "*.yml"], capture_output=True, text=True, check=True).stdout
    harness = {m: "reference-kernels problems/**/task.yml files: list (any commit)"
               for m in sorted(set(re.findall(r'^\+.*"name": *"([A-Za-z_]\w*)\.py"', log, re.M)))}
    harness["submission"] = harness.get("submission", "") or "kernelbot run_eval.py writes the entry as submission.py"
    harness.setdefault("validation", "kernelbot src/libkernelbot/task.py writes validation.py next to the submission")
    for m, why in {"libkernelbot": "src/libkernelbot", "modal_runner": MODAL, "modal_runner_archs": "src/runners/modal_runner_archs.py",
                   "nvcc_toolchain": "src/runners/nvcc_toolchain.py", "consts": "src/discord-cluster-manager/consts.py until 2025-07-23",
                   "run_eval": "src/discord-cluster-manager/run_eval.py until 2025-07-23"}.items():
        harness[m] = f"kernelbot {why} (shipped into the runner)"
    return {"about": "Generated by resolve_build_env.py. source: pypi | vendor_index:<host> | github_release:<repo> | git_checkout:<repo>@<ref> | image_base | apt",
            "images": images, "harness_local": harness,
            "checkout_scripts": {k: f"ROCm/aiter@f3be04a12a0c:{v}" for k, v in AITER_SCRIPTS.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernelbot", type=Path, required=True)
    ap.add_argument("--reference-kernels", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=HERE.parents[1] / "data/registry_cache")
    ap.add_argument("--out", type=Path, default=HERE / "runner_env.json")
    a = ap.parse_args()
    env = build(a.kernelbot, a.reference_kernels, Registry(a.cache))
    a.out.write_text(json.dumps(env, indent=1) + "\n")
    for im in env["images"]:
        direct = [d for d in im["dists"] if not d["transitive_of"]]
        non = [f"{d['dist']} ({d['source']})" for d in im["dists"] if d["source"] != "pypi"]
        print(f"{im['id']}: {len(direct)} direct + {len(im['dists']) - len(direct)} transitive; non-PyPI: {', '.join(non)}")
    print("harness_local:", sorted(env["harness_local"]))


if __name__ == "__main__":
    main()
