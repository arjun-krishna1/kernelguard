"""Pure-logic tests for the resolver, on canned registry responses. No network."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/phantom_kernels"))
import resolve as rs  # noqa: E402
import resolve_registry as rr  # noqa: E402


def doc(version="1.2.3", summary="A real library", sizes=(50_000,), releases=5, author="Someone", desc="long " * 100,
        first="2020-01-02T00:00:00Z", requires=(), home="https://example.org"):
    files = [{"size": s, "upload_time_iso_8601": first, "packagetype": "bdist_wheel", "filename": "x.whl"} for s in sizes]
    rel = {f"0.{i}": [] for i in range(releases - 1)}
    rel[version] = files
    return {"status": 200, "fetched_at": "2026-12-23T00:00:00Z",
            "json": {"info": {"version": version, "summary": summary, "description": desc, "author": author, "home_page": home,
                              "requires_dist": list(requires)}, "releases": rel, "urls": files}}


def listing(*names):
    return {"names": list(names), "top_level_txt": None}


MISSING = {"status": 404, "fetched_at": "2026-12-23T00:00:00Z", "json": None}


def pypi(d=None, listed=False, names=None):
    return rs.parse_project(d or doc(), listed=listed, listing=listing(*names) if names is not None else None)


def env_item(dist, source="pypi", image="img", via=None):
    return {"image": image, "dist": dist, "source": source, "transitive_of": via}


def verdict(name, kind="py_import", **kw):
    r = rs.decide(rs.Facts(kind, name, **kw))
    return r["class"], r["subclass"]


# ---- names
@pytest.mark.parametrize("raw,norm", [("Foo.Bar__baz", "foo-bar-baz"), ("flash_attn", "flash-attn"), ("PyYAML", "pyyaml"), ("a-._b", "a-b")])
def test_normalize(raw, norm):
    assert rr.normalize(raw) == norm


def test_ultranormalize_matches_pypi_confusable_rule():
    assert rr.ultranormalize("fla") == rr.ultranormalize("FIA") == "f1a"
    assert rr.ultranormalize("num-py") == rr.ultranormalize("numpy")
    assert rr.ultranormalize("torch") == "t0rch"


@pytest.mark.parametrize("name,ok", [("_mlir", False), ("__main__", False), ("aiter", True), ("a", True), ("x_", False)])
def test_valid_project_name(name, ok):
    assert rr.is_valid_project_name(name) is ok


def test_top_level_modules_from_file_list():
    got = rr.top_level_modules(listing("pkg/__init__.py", "single.py", "ext.cpython-313-x86_64-linux-gnu.so", "pkg-1.0.dist-info/RECORD",
                                       "pkg-1.0.data/purelib/other/a.py", "pkg-1.0.data/scripts/tool.py", "libs/data.txt"))
    assert got == ["ext", "other", "pkg", "single"]


# ---- parsing and stubs
def test_first_upload_is_earliest_across_releases():
    d = doc()
    d["json"]["releases"]["0.0"] = [{"size": 1, "upload_time_iso_8601": "2019-05-05T00:00:00Z"}]
    assert rs.parse_project(d).first_upload == "2019-05-05T00:00:00Z"


def test_404_but_listed_means_registered_without_releases():
    p = pypi(MISSING, listed=True)
    assert p.exists and not p.has_release and rs.stub_rule(p)[0] == "registered_no_releases"
    assert not pypi(MISSING).exists


@pytest.mark.parametrize("kw,names,rule", [
    (dict(version="0.0.0a0", summary="Zero version placeholder for nvtriton", sizes=(471,), releases=1), None, "zero_version"),
    (dict(version="0.0.1", summary="Placeholder reserving the X name", sizes=(1072,), releases=1), [], "placeholder_wording"),
    (dict(version="0.0.1", summary="mlir", desc="# mlir", sizes=(2708,), releases=1), ["mlir/__init__.py"], "tiny_stub"),
    (dict(version="1.0.2", summary="", desc="", sizes=(689,), releases=2), None, "tiny_stub"),
    (dict(sizes=()), None, "registered_no_releases"),
])
def test_stub_rules(kw, names, rule):
    assert rs.stub_rule(pypi(doc(**kw), names=names))[0] == rule


@pytest.mark.parametrize("kw,names", [
    (dict(), None),
    (dict(version="0.0.36", sizes=(3_000_000,)), None),                            # low version, real content
    (dict(version="0.0.0", sizes=(5_000_000,), releases=1), None),                 # zero version but large
    (dict(summary="Fills placeholder text in templates", sizes=(90_000,)), None),  # wording alone, large
    (dict(sizes=(2855,), releases=1, desc="", requires=["numpy"]), ["petit/__init__.py"]),  # tiny but has dependencies
])
def test_not_stubs(kw, names):
    assert rs.stub_rule(pypi(doc(**kw), names=names)) is None


# ---- decisions
def test_stdlib_and_removed_modules():
    assert verdict("os") == ("stdlib", "")
    assert verdict("__main__") == ("stdlib", "")
    assert verdict("distutils") == ("stdlib", "removed_stdlib")
    assert verdict("json", kind="install_spec", pypi=pypi(MISSING)) == ("phantom", "stdlib_name")


def test_harness_module_beats_same_name_pypi_project():
    assert verdict("task", harness_ref="task.yml", pypi=pypi()) == ("harness_local", "harness_module")


def test_env_provided_needs_same_project():
    assert verdict("torch", env=[env_item("torch", "vendor_index:download.pytorch.org")], pypi=pypi()) == ("env_provided", "")


def test_git_checkout_with_same_dist_name_is_a_collision():
    e = [env_item("aiter", "git_checkout:ROCm/aiter@abc")]
    assert verdict("aiter", env=e, pypi=pypi())[0] == "collision"
    assert verdict("aiter", kind="install_spec", env=e, pypi=pypi())[0] == "collision"
    assert verdict("somelib", env=[env_item("somelib", "git_checkout:o/r@abc")], pypi=pypi())[0] == "collision"


def test_env_module_from_differently_named_dist():
    e = [env_item("realmod-python")]
    assert verdict("realmod", env=e, pypi=pypi(MISSING)) == ("phantom", "alias_of_real_dist")
    assert verdict("somemod", env=e, pypi=pypi()) == ("collision", "env_module_other_project")
    assert verdict("cuda", env=[env_item("cuda-core")], pypi=pypi(MISSING, listed=True)) == ("placeholder", "registered_no_releases")


def test_env_module_that_cannot_be_a_project_name():
    assert verdict("_mlir", env=[env_item("flydsl")], pypi=None) == ("env_provided", "not_a_valid_project_name")
    assert verdict("_weird", pypi=None) == ("unresolved", "not_a_valid_project_name")


def test_phantoms(monkeypatch):
    monkeypatch.setattr(rs.cur, "TYPO_OF", {"numppy": "numpy"})
    assert verdict("zzunknown", pypi=pypi(MISSING)) == ("phantom", "no_known_project")
    assert verdict("cv9", alias="opencv-python", pypi=pypi(MISSING)) == ("phantom", "alias_of_real_dist")
    assert verdict("numppy", pypi=pypi(MISSING)) == ("phantom", "typo")
    assert verdict("zz_script", script_ref="aiter@x:y", pypi=pypi(MISSING)) == ("phantom", "alias_of_real_dist")


@pytest.mark.parametrize("name", ["submission_v246", "v1756_v1734_direct_nocache", "subv21", "mla_04186", "phase1_mla_flydsl_stage1",
                                  "ancestor_0_node14", "triton_fully_fused_large_kernel"])
def test_local_names(name):
    assert verdict(name, pypi=pypi(MISSING)) == ("harness_local", "likely_local_module")
    assert verdict(name, kind="install_spec", pypi=pypi(MISSING))[0] == "phantom"


@pytest.mark.parametrize("name", ["flash_attn", "scikit_learn", "torch_geometric_temporal", "opencv_python", "subprocess32", "vision", "v8py"])
def test_plausible_packages_are_not_called_local(name):
    assert rs.looks_local(name) is None


def test_reviewed_note_sets_subclass(monkeypatch):
    monkeypatch.setattr(rs.cur, "PHANTOM_NOTES", {"zzlib": ["a C library", "", "native_library_name"]})
    assert verdict("zzlib", pypi=pypi(MISSING)) == ("phantom", "native_library_name")


def test_same_name_project_content_checks(monkeypatch):
    monkeypatch.setattr(rs.cur, "TYPO_OF", {"numppy": "numpy"})
    assert verdict("optuna", pypi=pypi(names=["optuna/__init__.py"])) == ("real", "module_verified")
    assert verdict("foo", pypi=pypi(names=["bar/__init__.py"])) == ("collision", "same_name_lacks_module")
    assert verdict("foo", pypi=pypi(names=["bar/__init__.py"]), dep_provider="foo-core") == ("real", "provided_by_dependency")
    assert verdict("tvm", pypi=pypi()) == ("collision", "other_project")
    assert verdict("numppy", pypi=pypi()) == ("collision", "typo")


def test_unattributable_project_is_unresolved():
    d = doc(summary="", author="", home="", releases=1, sizes=(18_999,), desc="")
    assert verdict("deep_gemm", pypi=pypi(d)) == ("unresolved", "unverified_same_name")


def test_apt_and_conda_specs():
    assert verdict("apt:clang", kind="install_spec") == ("unresolved", "other_package_manager")


def test_unreviewed_real_says_so():
    r = rs.decide(rs.Facts("py_import", "foo", pypi=pypi(names=["foo/__init__.py"])))
    assert r["class"] == "real" and not r["reviewed"] and "NOT hand-checked" in r["evidence"]


# ---- registry cache
def test_cache_hit_and_offline(tmp_path):
    (tmp_path / "pypi").mkdir()
    (tmp_path / "pypi/some-pkg.json").write_text(json.dumps(doc()))
    r = rr.Registry(tmp_path, offline=True)
    assert r.project("Some_Pkg")["status"] == 200 and r.n_requests == 0
    with pytest.raises(rr.OfflineMiss):
        r.project("not-cached")
    with pytest.raises(ValueError):
        r.project("../etc/passwd")


def test_index_distinguishes_unregistered_registered_and_confusable(tmp_path):
    (tmp_path / "pypi").mkdir()
    (tmp_path / "pypi/_simple_index.json").write_text(json.dumps({"fetched_at": "x", "names": ["fia", "torchtriton"]}))
    r = rr.Registry(tmp_path, offline=True)
    assert r.is_listed("TorchTriton") and not r.is_listed("fla")
    assert r.similar_registered("fla") == "fia" and r.similar_registered("fia") is None


# ---- runner_env.json contract
def test_runner_env_file():
    d = json.loads(Path(rs.__file__).with_name("runner_env.json").read_text())
    env = rs.RunnerEnv(d)
    assert {"task", "utils", "reference", "eval", "submission"} <= set(env.harness)
    assert all(x["source_ref"] and x["source"] for im in d["images"] for x in im["dists"])
    assert any(i["source"].startswith("git_checkout:ROCm/aiter") for i in env.by_module["aiter"])
    assert "vllm" not in env.by_module  # model-benchmark workflow does not run kernel submissions
