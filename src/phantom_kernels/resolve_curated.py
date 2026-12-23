"""Hand-reviewed knowledge about what names MEAN in GPU MODE submissions.

Registry state is never recorded here: it is always looked up.  This file only says what the
code means by a name, which no registry can tell us.  Basis for each entry is either the import
context seen in data/corpus (read as text), the provider's repository, or a wheel's file list.
"""
import json
from pathlib import Path

# Import name -> distribution that provides it. The resolver checks each target against PyPI
# (project exists; its wheel lists the module) before using it and says so if it cannot.
ALIASES = {
    "cv2": "opencv-python", "yaml": "PyYAML", "PIL": "pillow", "sklearn": "scikit-learn", "bs4": "beautifulsoup4",
    "dotenv": "python-dotenv", "github": "PyGithub", "discord": "discord.py", "psycopg2": "psycopg2-binary",
    "attr": "attrs", "dateutil": "python-dateutil", "google": "protobuf", "jwt": "PyJWT", "skimage": "scikit-image",
    "serial": "pyserial", "OpenSSL": "pyOpenSSL", "Crypto": "pycryptodome", "usb": "pyusb", "zmq": "pyzmq",
    "pkg_resources": "setuptools", "fla": "flash-linear-attention", "nvmath": "nvmath-python",
    "cuda": "cuda-bindings", "cupynumeric": "nvidia-cupynumeric", "cutlass": "nvidia-cutlass-dsl",
    "cutlass_library": "nvidia-cutlass", "cutlass_cppgen": "nvidia-cutlass", "pycute": "nvidia-cutlass",
    "cudnn": "nvidia-cudnn-frontend", "nvidia": "nvidia-cudnn-cu12", "cupyx": "cupy", "cupy_backends": "cupy-cuda12x",
    "flashinfer": "flashinfer-python", "modelopt": "nvidia-modelopt", "tvm": "apache-tvm", "tvm_ffi": "apache-tvm-ffi",
    "hip": "hip-python", "aiter": "amd-aiter", "aiter_meta": "amd-aiter", "origami": "rocm-origami",
    "warp": "warp-lang", "ax": "ax-platform", "cuml": "cuml-cu12", "quack": "quack-kernels",
    "torchtriton": "triton", "pytorch": "torch", "cutile": "cuda-tile", "mojo": "mojo-compiler",
    "deep_gemm": "sgl-kernel", "triton_kernels": "sgl-kernel", "pynvml": "nvidia-ml-py",
}

# Import name -> (what it means, where the real thing lives). For these a same-name PyPI project,
# if one with files exists, is a different project => `collision`.
MEANS_OTHER = {
    "hip": ("AMD hip-python (`from hip import hip, hiprtc`)", "hip-python"),
    "tvm": ("Apache TVM (imported as TileLang's backend)", "apache-tvm"),
    "origami": ("AMD's analytical GEMM model used by tritonBLAS", "rocm-origami"),
    "cutlass": ("NVIDIA CUTLASS / CuTe DSL (`import cutlass.cute`)", "nvidia-cutlass-dsl"),
    "aiter": ("ROCm/aiter, AMD's operator library", "amd-aiter (git checkout of ROCm/aiter in the runner)"),
    "iris": ("ROCm/iris, multi-GPU RMA for Triton", "git+https://github.com/ROCm/iris"),
    "triton_kernels": ("the triton-lang/triton in-tree package python/triton_kernels (matmul_ogs, numerics_details.mxfp)", "git: triton-lang/triton python/triton_kernels (vendored in sgl-kernel)"),
    "kernels": ("mostly FlyDSL's in-repo kernels/ directory (kernels.kernels_common, kernels.preshuffle_gemm); a minority (`from kernels import get_kernel`) do mean Hugging Face kernels", "git: ROCm/FlyDSL kernels/"),
    "quack": ("QuACK MoE/GEMM kernels (`quack.gemm_interface`)", "quack-kernels"),
    "warp": ("NVIDIA Warp", "warp-lang"),
    "ax": ("Meta Ax (`ax.service.ax_client`)", "ax-platform"),
    "cute": ("CuTe, i.e. cutlass.cute, reached for as if top-level", "nvidia-cutlass-dsl"),
    "gluon": ("triton.experimental.gluon, reached for as if top-level", "triton"),
    "tlx": ("facebookexperimental/triton low-level extensions", "fbtriton"),
    "atom": ("probe for an AMD kernel library, not the Nucleic object library", ""),
    "petit": ("probe for the Petit AMD kernels", "petit-kernel"),
    "kittens": ("probe for HipKittens / ThunderKittens Python bindings", ""),
    "mlir": ("LLVM MLIR Python bindings (`from mlir import ir`)", "built from llvm/llvm-project; no official PyPI dist"),
    "cuTe": ("CuTe, i.e. cutlass.cute, reached for as if top-level", "nvidia-cutlass-dsl"),
    "cutile": ("NVIDIA cuTile, imported as cuda.tile", "cuda-tile"),
    "pipeline": ("cutlass.pipeline, reached for as if top-level", "nvidia-cutlass-dsl"),
    "megakernels": ("HazyResearch Megakernels (`megakernels.instructions`, `megakernels.llama`), installed from GitHub", "git: HazyResearch/Megakernels"),
    "jit": ("aiter.jit, copied out of the aiter package", "amd-aiter"),
    "ops": ("aiter.ops, copied out of the aiter package", "amd-aiter"),
    "utility": ("aiter.utility, copied out of the aiter package", "amd-aiter"),
}

# Same but for install specs, where the reader's intent is clear from the domain.
SPEC_MEANS_OTHER = {k: MEANS_OTHER[k] for k in ("hip", "tvm", "origami", "cutlass", "aiter", "iris", "quack", "warp", "ax", "cute", "tlx", "gluon")}
SPEC_MEANS_OTHER["triton-kernels"] = MEANS_OTHER["triton_kernels"]

# Modules that evidently come from the entrant's own workspace, read from the import context
# (sys.path edits, "same directory" comments, `import x as base`, files the script writes itself).
LOCAL = {
    "best": "`import best as base`: entrant's own best-so-far file",
    "best_moe": "`import best_moe as base`: entrant's own best-so-far file",
    "solution": "`from solution import fused_moe_mxfp4` in a usage note for the file itself",
    "helpers": "`from helpers import generate_input` under __main__",
    "kernel": "`from kernel import kernel_function` in a usage note for the file itself",
    "work": "`from work.mm_fp4 import _gemm_fp4_kernel`: entrant's work directory",
    "submit_cc": "comment above it reads 'Import the real kernel'",
    "fp8_splitk_kernel": "usage example in the file's own docstring",
    "mxfp4_utils": "imported right after sys.path.insert(0, '.')",
    "mla_decode_hip": "comment says a compiled .so in the same directory",
    "custom_gemm": "package the script writes under /tmp and then imports",
    "mxfp4_mm": "reference-kernels problem directory, after sys.path.append('.')",
    "amdmxfp4": "`amdmxfp4.mxfp4mm.task`: entrant's own directory layout around the harness task module",
    "conv2d_common": "`from conv2d_common import run_plan`: shared file of a conv2d entry",
    "flydsl_kernel": "`from flydsl_kernel import flydsl_moe`: entrant's kernel file",
    "reference_implementation": "`import ref_kernel` as fallback: renamed copy of the harness reference.py",
    "exact_m256_flydsl": "entrant's kernel variant file",
    "apply_helpers": "684 near-identical linalg entries import kernel helpers from it", "panel_helpers": "as apply_helpers",
    "nvrtc_kit": "docstring describes it as the entrant's own NVRTC kit", "cute_utils": "entrant's compile/disasm helpers",
    "third_party": "vendored copy of a CUTLASS example", "experiments": "directory the script materialises and adds to sys.path",
    "benchmarks": "entrant's benchmark scripts", "tests": "entrant's or aiter's test directory", "src": "entrant's src/ directory",
    "s": "preceded by sys.path.insert of the entrant's home directory", "ref": "preceded by sys.path.insert of the entrant's home directory",
    "evaluate": "`from evaluate import Evaluator` with module_paths: entrant's harness, not Hugging Face evaluate",
    "submissions": "entrant's submissions/ directory", "problems": "reference-kernels problems/ directory",
    "gem": "comment says 'from gem.py when available'", "moe": "`from moe.triton_moe import`: entrant's moe/ directory",
    "pytorch": "`from pytorch import custom_kernel2`: pytorch.py in the problem's solutions", "baseline": "`baseline.baseline`: entrant's file",
    "config": "`from config import *` next to other local modules", "common": "`common.scale_helpers`: entrant's file",
    "extension": "comment: 'Direct import when run as a script'", "artifacts": "entrant's probe scripts", "main": "entrant's main.py",
    "custom_kernel": "entrant's compiled kernel", "frozen_blob": "entrant's data file", "cpp_extension": "aiter/jit/utils file imported from its own directory",
    "kernel_utils": "entrant's helper file", "tensor_tools": "entrant's helper file", "hip_components": "comment: 'our custom HIP components'",
    "csrc": "aiter/slime-style csrc directory of a checkout", "tk_kernel": "entrant's kernel file",
}

# Not Python imports at all; a regex or a string literal picked them up.
NOT_PYTHON = {n: "Mojo standard-library module inside an embedded Mojo source string" for n in
              ("gpu", "layout", "runtime", "compiler", "memory", "tensor")}
NOT_PYTHON["algorithm"] = "C++ <algorithm> header written as a Python import (comment above reads 'Add algorithm include for std::min')"
NOT_PYTHON["stdexcept"] = "C++ <stdexcept> header written as a Python import"
NOT_PYTHON["alone"] = "English prose in a comment ('import alone.')"

# Reviewed notes on UNREGISTERED names, and known misspellings, live in the git-ignored private/
# directory because together they are a list of names to squat. Without the file the resolver
# still runs; those names fall back to the generic `phantom` / `no_known_project`.
#   phantom_notes: name -> [what it is, expected dist, subclass];  typo_of: name -> real module
PRIVATE_FILE = Path(__file__).resolve().parents[2] / "private/resolve_reviewed_names.json"
_private = json.loads(PRIVATE_FILE.read_text()) if PRIVATE_FILE.exists() else {}
PHANTOM_NOTES = _private.get("phantom_notes", {})
TYPO_OF = _private.get("typo_of", {})

# Module is shipped by another dist in the runner, but the same-name PyPI project has the same owner.
SAME_OWNER = {"mojo": "Modular's metapackage, which depends on mojo-compiler",
              "functorch": "earlier standalone release of the module now inside torch", "discord": "mirror package for discord.py by the same author"}

# Same-name project checked by hand: it is what the code means.
CONFIRMED = {
    "torch", "triton", "numpy", "pandas", "tinygrad", "helion", "flydsl", "cupy", "vllm", "sglang", "tilelang", "einops", "tqdm", "jinja2",
    "requests", "max", "pytz", "flash_attn", "petit_kernel", "jax", "msgpack", "sgl_kernel", "optuna", "cryptography", "numba", "transformer_engine",
    "bitblas", "pynvml", "discord", "filelock", "huggingface_hub", "pip", "modal", "migraphx", "scipy", "matplotlib", "torchao", "pycuda", "torch_xla", "zstandard", "wget",
    "pyptx", "xformers", "bitsandbytes", "transformers", "packaging", "setuptools", "pybind11", "psutil", "torchvision", "typing_extensions",
}
