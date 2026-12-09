import json
import shutil

from conftest import FAST, FEWER_STEPS, edited
from test_campaign import campaign, scripted  # noqa: F401  (campaign is a fixture)

from harness.adapter import starting_code
from harness.gpu import bench
from harness.runners import LocalRunner

CHECK = '''import json, os
from harness.gpu import bench

case = bench.cases([2])[0]
out = {}
for name, folder, worker in (("mine", ".", False), ("other", os.environ["BEST_CODE"], True)):
    code = bench.load(folder, worker=worker)
    warm = bench.warm(code, case)
    made = bench.output(code, case)
    found = bench.check(code, case, made=made["output"])
    out[name] = {"warm": warm > 0, "seconds": made["seconds"] > 0, "within": made["within"], "fails": found["fails"],
                 "error": found.get("step", {}).get("error"), "loop": "loop" in found,
                 "decode": found.get("decode", {}).get("mean")}
out["final"] = bench.state(case, 8).shape == bench.state(case, 0).shape
out["limits"] = bench.limits().steps.error
print(json.dumps(out))
'''


def test_a_script_checks_code_as_a_test_does_against_the_practice_originals(store, tmp_path):
    code = shutil.copytree(starting_code("fake"), tmp_path / "code")
    (code / "check.py").write_text(CHECK)
    other = edited(tmp_path, "fewer", *FEWER_STEPS)
    runner = LocalRunner(str(store.root), homes=tmp_path / "homes")
    result, _ = runner.scratch({"target": "fake", "campaign": "c1", "code": str(code), "best": str(other),
                                "script": "check.py", "arguments": [], "seconds": 120, "gpu": "cpu",
                                "originals": "originals"})
    assert result["exit_code"] == 0, result["stderr"]
    made = json.loads(result["stdout"])
    assert made["mine"] == {"warm": True, "seconds": True, "within": True, "fails": [], "error": 0.0, "loop": True,
                            "decode": 0.0}
    assert "steps" in made["other"]["fails"] and not made["other"]["within"]  # seven steps in place of eight
    assert made["final"] and made["limits"] > 0


def test_two_versions_of_the_code_load_in_one_process(store, tmp_path):
    code = shutil.copytree(starting_code("fake"), tmp_path / "code")
    (code / "two.py").write_text("import os\nfrom harness.gpu import bench\ncase = bench.cases([2])[0]\n"
                                 "mine, other = bench.load(), bench.load(os.environ['BEST_CODE'])\nimport fakemodel\n"
                                 "print(bench.output(mine, case)['within'], bench.output(other, case)['within'], "
                                 "fakemodel.STEPS)\n")
    runner = LocalRunner(str(store.root), homes=tmp_path / "homes")
    result, _ = runner.scratch({"target": "fake", "campaign": "c1", "code": str(code),
                                "best": str(edited(tmp_path, "fewer", *FEWER_STEPS)), "script": "two.py",
                                "arguments": [], "seconds": 120, "gpu": "cpu", "originals": "originals"})
    assert result["stdout"] == "True False 7\n", result["stderr"]  # an import after the loads finds the last one


def test_a_worker_that_a_script_loads_has_the_scripts_home_where_its_compile_caches_last(store, tmp_path):
    code = shutil.copytree(starting_code("fake"), tmp_path / "code")
    (code / "home.py").write_text(
        "from harness.gpu import bench\nworker = bench.load(worker=True)\n"
        "variables = open(f'/proc/{worker.process.pid}/environ', 'rb').read().decode().split('\\0')\n"
        "print(*(variable for variable in variables if variable.startswith('HOME=')))\n")
    runner = LocalRunner(str(store.root), homes=tmp_path / "homes")
    for warm in (False, True):
        result, _ = runner.scratch({"target": "fake", "campaign": "c1", "code": str(code), "script": "home.py",
                                    "arguments": [], "seconds": 60, "gpu": "cpu", "originals": "originals",
                                    "warm": warm})
        assert result["stdout"] == f"HOME={runner.home('c1')}\n", result["stderr"]
    runner.close()


def test_a_script_without_stored_originals_learns_why(store, tmp_path):
    code = shutil.copytree(starting_code("fake"), tmp_path / "code")
    (code / "check.py").write_text("from harness.gpu import bench\nbench.check(bench.load(), bench.cases()[0])\n")
    runner = LocalRunner(str(store.root), homes=tmp_path / "homes")
    result, _ = runner.scratch({"target": "fake", "campaign": "c1", "code": str(code), "script": "check.py",
                                "arguments": [], "seconds": 60, "gpu": "cpu", "originals": "none"})
    assert result["exit_code"] == 1 and "no stored originals" in result["stderr"]


def test_a_campaigns_scratch_run_checks_against_the_originals_of_its_gpu_type(campaign, tmp_path):
    probe = ("from harness.gpu import bench\ncase = bench.cases()[0]\n"
             "best = bench.load(os.environ['BEST_CODE'], worker=True)\n"
             "print('fails', bench.check(bench.load(), case)['fails'], bench.output(best, case)['within'])\n")
    report = scripted(campaign, tmp_path, f"pathlib.Path('scratch').mkdir()\n"
                      f"pathlib.Path('scratch/probe.py').write_text('import os\\n' + {probe!r})\n"
                      f"edit({FAST[0]!r}, {FAST[1]!r})\nout['probe'] = run('.harness/bin/scratch', 'scratch/probe.py')")
    assert "fails [] True" in report["probe"]


def test_a_script_reads_the_practice_cases_of_the_workload_of_its_campaign(monkeypatch):
    monkeypatch.setenv("SCRATCH_TARGET", "fake")
    monkeypatch.setenv("PRACTICE_ORIGINALS", "originals")
    assert [case.id for case in bench.cases()] == ["p1", "p2", "p3"] and "workload" not in bench.job()
    monkeypatch.setenv("SCRATCH_WORKLOAD", "batched")
    assert [case.id for case in bench.cases([2])] == ["p2b"] and bench.job()["workload"] == "batched"
