import json
from pathlib import Path
from types import SimpleNamespace

from conftest import base_job, edited

from harness.adapter import starting_code
from harness.gpu.arm import tool_env
from harness.gpu.evaluate import CACHE_FOLDERS, DEFAULTS, restore_caches, run_job, save_caches

# The fake model with a kernel cache: it writes one file under the home folder when it is imported.
CACHING = ("STEPS = 8", "STEPS = 8\nfrom pathlib import Path\nKERNEL = Path.home() / '.cache' / 'kernels' / 'blur'\n"
           "print('cache hit' if KERNEL.exists() else 'cache miss', flush=True)\nKERNEL.parent.mkdir(parents=True, exist_ok=True)\n"
           "KERNEL.write_text('compiled')")


def test_a_cache_keeps_only_the_files_in_the_cache_folders(tmp_path, store):
    first, second = (SimpleNamespace(name="candidate", status="ok", out=tmp_path / name) for name in ("a", "b"))
    kernel = first.out / "home" / ".triton" / "cache" / "kernel.so"
    kernel.parent.mkdir(parents=True)
    kernel.write_text("compiled")
    (kernel.parent / "link").symlink_to("/etc/passwd")
    (first.out / "home" / "notes.txt").write_text("not a cache")
    job = DEFAULTS | {"mode": "evaluate", "groups": ["practice"], "caches": {"candidate": {"read": ["c.tar"], "write": "c.tar"}}}
    save_caches([first], job, store)
    (second.out / "home").mkdir(parents=True)
    restore_caches([second], job, store)
    assert sorted(str(path.relative_to(second.out)) for path in second.out.rglob("*") if path.is_file()) == \
        ["home/.triton/cache/kernel.so"]


def test_every_folder_of_a_kernel_tool_is_in_a_stored_cache_folder(tmp_path):
    folders = {name: value for name, value in tool_env(tmp_path).items() if name.endswith("_DIR")}
    assert "TORCHINDUCTOR_CACHE_DIR" in folders
    for name, value in folders.items():
        assert any(Path(value).is_relative_to(tmp_path / cache) for cache in CACHE_FOLDERS), name


def test_only_a_run_with_no_hidden_case_writes_a_cache(store, tmp_path):
    arms = {"best": str(starting_code("fake")), "candidate": str(edited(tmp_path, "caching", *CACHING))}
    caches = {"candidate": {"read": ["seed.tar", "mine.tar"], "write": "mine.tar"}}
    logs = []
    for name, groups in (("first", ["practice", "hidden"]), ("second", ["practice"]), ("third", ["practice", "hidden"])):
        (tmp_path / name).mkdir()
        run_job(base_job(store, mode="evaluate", arms=arms, out=name, groups=groups, caches=caches), tmp_path / name)
        assert json.loads(store.get(f"{name}/result.json"))["arms"]["candidate"]["status"] == "ok"
        logs.append(store.get(f"{name}/logs/candidate.log").decode().strip())
        assert store.exists("mine.tar") == (name != "first")  # the run with hidden cases wrote nothing
    assert logs == ["cache miss", "cache miss", "cache hit"]


def test_a_job_with_a_quick_stage_writes_the_cache_from_before_its_hidden_cases(store, tmp_path):
    arms = {"best": str(starting_code("fake")), "candidate": str(edited(tmp_path, "caching", *CACHING))}
    never = {"min_effect": -1.0, "worst_kind": 10.0}  # no timing stops this job
    stop = {"limits": {"mean": 0.01, "worst": 0.5}, "rule": never}
    job = base_job(store, mode="evaluate", arms=arms, out="staged", stop=stop, quick=["1"],
                   caches={"candidate": {"read": [], "write": "mine.tar"}})
    run_job(job, tmp_path)
    made = json.loads(store.get("staged/result.json"))["arms"]["candidate"]
    assert made["status"] == "ok" and len(made["runs"]) == 4 and store.exists("mine.tar")
