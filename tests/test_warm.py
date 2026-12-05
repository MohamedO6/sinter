import os
import shutil
import sys
import time
from pathlib import Path

import pytest

from harness.adapter import starting_code
from harness.gpu.arm import HARNESS_ROOT
from harness.gpu.processes import SCRATCH_USER, of_user
from harness.gpu.warm import WarmSession

ROOT = os.geteuid() == 0


class Scripts:
    """A warm session of the fake target, and a copy of the workspace for each script."""

    def __init__(self, folder: Path):
        self.folder, self.count = folder, 0
        home = folder / "home"
        home.mkdir(parents=True)
        if ROOT:
            os.chown(home, SCRATCH_USER, SCRATCH_USER)
        env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(HARNESS_ROOT), "HOME": str(home), "TMPDIR": str(home),
               "PYTHONDONTWRITEBYTECODE": "1"}
        self.session = WarmSession(folder / "session", sys.executable, "fake", "", env)
        (folder / "session").mkdir()

    def run(self, text: str, *arguments: str, seconds: float = 30, edit: tuple[str, str] | None = None) -> dict:
        self.count += 1
        run = self.session.runs / str(self.count)
        code = shutil.copytree(starting_code("fake"), run / "code")
        if edit:
            (code / "fakemodel.py").write_text((code / "fakemodel.py").read_text().replace(*edit))
        (code / "try.py").write_text(text)
        out = run / "out"
        out.mkdir()
        if ROOT:  # the script writes what it prints there
            for folder in (run, out):
                os.chown(folder, SCRATCH_USER, SCRATCH_USER)
        done = self.session.run({"code": str(code), "script": "try.py", "arguments": list(arguments),
                                 "stdout": str(run / "stdout"), "stderr": str(run / "stderr"),
                                 "variables": {"SCRATCH_OUT": str(out)}}, seconds)
        return done | {"stdout": (run / "stdout").read_text(), "stderr": (run / "stderr").read_text()}


@pytest.fixture
def scripts(tmp_path):
    made = Scripts(tmp_path)
    yield made
    made.session.stop()


def test_what_a_script_sets_up_stays_for_the_next_and_the_agents_code_is_imported_again(scripts):
    first = scripts.run("import os, sys, fakemodel\nimport harness.gpu.processes as kept\n"
                        "kept.FROM_FIRST = os.getpid()\nprint(fakemodel.STEPS, sys.argv[1:])\n", "a")
    second = scripts.run("import os, fakemodel\nimport harness.gpu.processes as kept\n"
                         "print(kept.FROM_FIRST == os.getpid(), fakemodel.STEPS)\n", edit=("STEPS = 8", "STEPS = 7"))
    assert first["new"] and first["exit_code"] == 0 and first["stdout"] == "8 ['a']\n"
    assert not second["new"] and second["stdout"] == "True 7\n" and second["ended"] is None


def test_a_script_gets_its_variables_and_its_working_folder(scripts):
    done = scripts.run("import os, pathlib\npathlib.Path(os.environ['SCRATCH_OUT'], 'a.txt').write_text('x')\n"
                       "print(pathlib.Path.cwd().name, pathlib.Path('fakemodel.py').exists())\n")
    assert done["stdout"] == "code True\n" and (scripts.session.runs / "1" / "out" / "a.txt").read_text() == "x"


def test_an_exit_code_and_an_error_come_back_and_the_session_goes_on(scripts):
    assert scripts.run("import sys\nsys.exit(3)\n")["exit_code"] == 3
    failed = scripts.run("print('before')\nraise ValueError('broken kernel')\n")
    assert failed["exit_code"] == 1 and "ValueError: broken kernel" in failed["stderr"]
    assert failed["stdout"] == "before\n" and not failed["new"] and failed["ended"] is None
    assert not scripts.run("print('again')\n")["new"]


def test_a_script_past_its_time_and_a_process_that_ends_end_the_session(scripts):
    slow = scripts.run("import time\nprint('started', flush=True)\ntime.sleep(60)\n", seconds=1)
    assert slow["timed_out"] and slow["seconds"] < 10 and "time limit" in slow["ended"] and slow["stdout"] == "started\n"
    assert scripts.run("print(1)\n")["new"]
    crashed = scripts.run("import os\nos._exit(5)\n")
    assert crashed["exit_code"] == 5 and not crashed["timed_out"] and "ended" in crashed["ended"]
    assert scripts.run("print(1)\n")["new"]


@pytest.mark.skipif(not ROOT, reason="only as root does the session run as a user of its own")
def test_nothing_of_the_session_runs_between_scripts(scripts):
    # A thread and a process of their own that each write the time, every 10 ms.
    writer = "import time\nwhile True:\n    open({!r}, 'a').write('x')\n    time.sleep(0.01)\n"
    beats, child = scripts.folder / "beats", scripts.folder / "child"
    for path in (beats, child):
        path.touch()
        path.chmod(0o666)
    scripts.run(f"import subprocess, sys, threading\nthreading.Thread(target=exec, args=({writer.format(str(beats))!r},),"
                f" daemon=True).start()\nsubprocess.Popen([sys.executable, '-c', {writer.format(str(child))!r}], "
                "start_new_session=True)\nimport time\ntime.sleep(0.3)\n")
    sizes = beats.stat().st_size, child.stat().st_size
    time.sleep(0.5)
    assert (beats.stat().st_size, child.stat().st_size) == sizes and sizes[0] > 0 and sizes[1] > 0
    assert set(of_user(SCRATCH_USER).values()) == {"T"}
    scripts.run("import time\ntime.sleep(0.3)\n")
    assert beats.stat().st_size > sizes[0]  # the next script continues them
    scripts.session.stop()
    assert set(of_user(SCRATCH_USER).values()) <= {"Z"}  # what is left waits for its parent to read its end


def test_a_held_value_lasts_until_a_script_changes_it_in_place(scripts):
    keep = ("import numpy as np\nfrom harness.gpu import bench\n"
            "w = bench.keep('w', lambda: print('made') or np.zeros(4))\n")
    assert scripts.run(keep)["stdout"] == "made\n"
    changed = scripts.run(keep + "w[0] = 1.0\n")
    assert changed["stdout"] == "" and changed["dropped"] == ["w"]
    assert scripts.run(keep)["stdout"] == "made\n"
