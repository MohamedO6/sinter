# inference-testing

A coding agent (headless Claude Code) makes the inference of an open-weight model faster without changing its output. It changes the inference code in a loop, and the harness judges each change on hidden cases that the agent never sees. A change is kept only when every output matches the original model's output within limits calibrated for the target, and when it is faster by more than the noise of the timing explains. The targets are FLUX 3 Image Klein (FP8), Ming-Image-0.2-Design, Amazon Ergo and Qwen 3.8 27B, plus two tiny models that run on a CPU, `fake` and `fake_llm`, for tests of the harness.

Results: FLUX 3 Image Klein runs 4.41x faster on one B200, from 1.94 s to 0.44 s per image (the mean over its 24 kinds of input, batch size 1), for about $260 of GPU time. Ming-Image-0.2-Design runs 2.63x faster, for about $32.

## Requirements

- Python 3.11 or later.
- For a real target:
  - a Modal account, which runs the GPUs;
  - an S3 bucket and an AWS key that can read and write it, for the store;
  - a Claude Code login, for the agent;
  - a Hugging Face token, for a gated model.

[`.env.example`](.env.example) lists every setting that the harness reads. Copy it to `.env` and fill in what you need.

## Try it free

The `fake` target runs on this machine's CPU, needs no settings and costs nothing. From a fresh clone:

```
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
harness originals --target fake --local --store store
harness submit --target fake --local --store store --candidate targets/fake/code
cp -r targets/fake/code fast && patch -s -d fast -p1 < targets/fake/calibration/fast.patch
harness submit --target fake --local --store store --candidate fast
harness campaign --target fake --local --store store --gpu-dollars 1 --agent-dollars 1 --hours 1 --max-failures-in-a-row 1 --max-iterations 0
```

- `originals` makes the original outputs of the starting code and keeps them in the folder `store`.
- The first `submit` judges the starting code against itself. The verdict is `rejected`: it is not faster.
- The patch computes each row of the fake model once instead of four times, with the same output.
- The second `submit` judges the patched code. The verdict is `kept`: every output is the same, and each kind is 75% faster.
- `campaign` with `--max-iterations 0` sets up a campaign and stops before the agent's first session. Without it, the agent works on the code; that needs a Claude Code login and spends Claude budget, up to `--agent-dollars`.

A campaign folder holds the agent's workspace. It is in `/var/tmp/inference-campaigns` on Linux and `/Users/Shared/inference-campaigns` on macOS; `HARNESS_CAMPAIGNS` names another. As root, the harness runs the code under test as the user `nobody`, so the clone must be in a folder that `nobody` can read. Delete `store` and `fast` when you are done.

## Costs

A real target runs on rented Modal GPUs, B200s by default. `weights`, `originals`, `calibrate`, `profile`, `submit` and `campaign` start paid runs at once: no command asks for confirmation. A campaign stops at its caps, and then measures its final best once more on the GPU. `harness smoke` spends up to $8 of Claude budget.

The spec is in Notion: [Spec: General-purpose inference optimization harness](https://app.notion.com/p/41d046be18798173b5d5eb69fe15106e).

## How it works

A campaign is a loop. A coding agent (headless Claude Code) changes the inference code of a model. The harness runs the change and the current best on the same GPU, compares the outputs to the original outputs, and keeps the change only if the outputs match and it is faster. The spec has the design.

A target has kinds of input. A case of a kind is a prompt with the target's own parameters: an image size for an image model, or a batch, a number of prompt tokens and a number of new tokens for a language model. A change is kept when all of these hold:

- Every output is correct, on every kind: it matches its original, or its single steps show that the code computes what the original code computes (see Single steps).
- The time per output, averaged over the kinds with each kind counting the same, is lower by more than z times its uncertainty, and by at least 0.2% (`min_effect` in `harness/verdict.py`). The uncertainty comes from the spread of the timed runs of each kind inside each pair of processes of the test, or from the difference between the pairs when that is larger, since a process can be faster or slower on a kind for as long as it runs; each pair counts the same. z grows with each look of the test at its gain: look j may keep unchanged code by chance at most 1 / (j (j + 1)) as often as one look at 2.5 (`noise_z`), so all the looks together keep it no more often than one look at 2.5. z is 2.74 at the first look and 3.08 at the second.
- The later runs of a hidden prompt gain no more than its first run, beyond what noise explains. A gain from an earlier run of the same prompt, such as a cache of its results, does not count.
- No kind is more than 10% slower by more than its noise explains: the mean of its runs, less 2.5 times its uncertainty.
- Its peak GPU memory is at most 25% above that of the best, so that both still fit on one GPU.

The agent tests a change with `test`, which is one GPU run in two stages:

- The quick stage runs the practice prompt of the kinds that the agent names, three times each. The agent sees the difference from the original output, the rule that passed it with its single-step checks, and the time against the current best. The test ends there, with no verdict, if the code fails or an output is not correct. The agent can then change the code and test again.
- The full stage runs every kind, the named kinds first and then the smallest kind first, by the product of its parameters: a short warm-up of the shape, then the hidden prompt, timed and compared three times in a row in each arm (`TIMED_PASSES` in `harness/config.py`). The arms take turns, and the arm that goes first alternates from one run to the next and between kinds, so that a drift over time moves both alike. It stops after the first kind at which the change can no longer be kept: an output is not correct, a kind is more than 10% slower, or the gain that a kept change needs is out of reach even if every kind that is left gains 1.5 times the best gain so far (and at least 2%) and adds no uncertainty. Then the test looks at the gain. While the gain is neither kept nor out of reach, the test stops both arms, loads them again in a fresh pair of processes and times the kinds there before its second look (`looks`). It times each kind in proportion to the spread of its runs over the square root of the time of one run, a kind that it times gets a short warm-up and two runs at least, and the second pair takes at most 240 s with its load (`extra_seconds`). The gain is out of reach when, if the true gain were the one measured so far, those runs would bring it over the bar of the next look less than 1 time in 10 (`reach_chance`). The early stop counts on such a second pair too. A test of the same files (the same git tree) against the same best as earlier tests of the campaign pools their runs with its own: each of their pairs of processes is one more pair, and their looks count, so its first look is the one after their last, and all the looks of the series together keep unchanged code no more often than one look at 2.5. Its own outputs alone decide whether its outputs are correct, and its record names the tree and the tests that it pooled with. The outcome of the last look is the verdict. The answer shows the gain with its uncertainty, the gain that a kept change needed, how many runs each prompt had, what each look found, and the change of each kind with its own uncertainty.

A verdict does not end the session. After a kept test the commit is the new best, and the agent can start its next change from it. After a rejected test the workspace is the best with the agent's files on top, not committed, so the agent can fix them and test again or reset to the best. Each test with a verdict is an attempt of its own. An iteration is one session. It counts as one evaluation with no kept change when it ends with no kept test (a step of a project counts by the project's rules), and a kept test sets the count of evaluations in a row with no kept change to 0. When the session ends, files that no attempt holds are stored as an attempt with the verdict `unfinished`.

A session ends when the agent stops, after 3 hours (`ITERATION_S` in `harness/config.py`), or 10 minutes (`GRACE_S`) after the hours of the campaign are used. It has no limit on its turns, and Claude Code stops it when it has spent what is left of the agent budget. Once what is left of the GPU budget does not pay for one more run at the cost of the last one, or the hours of the campaign are used, `test`, `checkpoint` and `scratch` run nothing: they tell the agent that the campaign is ending and that it should write its handoff.

After the quick stage, each arm makes one more output of the first kind that the agent names, under the profiler. The output is not timed for the verdict and not compared. The agent gets the two profiles side by side: the stages, the time the GPU is busy and idle, and the operations and kernels whose GPU time differs most. The profiles go to the store with the test, under `profiles/`, and `kb profile <test id>` shows them again.

The harness stores the answer of each test and checkpoint with it, as `answer.txt`, and `kb test <test id>` shows it again. For a test from before it stored answers, `kb test` shows the record of the attempt.

The first test or checkpoint on a best also profiles that best on every kind, before any case: one output of the practice prompt of each kind, after a warm-up of its shape. That adds a short warm-up and one profiled output per kind to that one test, and no sandbox. A campaign profiles its first best in a run of its own. Such a profile holds every stage, with the time of each occurrence, and every operation and kernel, by its whole name and with the stage that it belongs to. A target marks its stages; FLUX 3 Image Klein marks the text encoder, each step and the decode, and Ming-Image-0.2-Design the language model with its connector, each step and the decode. The briefing shows one line per kind and the first kind in more detail, and the agent reads the whole profile of each kind in `.harness/profiles/<kind>.txt` and `.json` in its workspace.

`scratch <script.py> [arguments]` runs one Python script of the agent on a GPU of the campaign's type, with the image and the packages of an evaluation, and returns its exit code, its time and the tail of what it printed. The whole of what it printed, up to 4 MB of each stream, goes to `.harness/scratch/<run>.stdout` and `.stderr`. No evaluation runs and no attempt is recorded. The script runs in a copy of the workspace, with the target's code and the harness importable, and with `$WEIGHTS_DIR` pointing at the weights, read-only. The code of the current best is in `../best`, which `$BEST_CODE` names. Files that it writes to `$SCRATCH_OUT` come back to `.harness/scratch/<run>/`. The agent keeps its scripts in `scratch/`, which git ignores, so a test never sees them.

- It runs like the code under test in an arm: without the harness's secrets, as an unprivileged user, with no store and nothing about hidden cases in its sandbox. On Modal its sandbox has no network.
- `$PRACTICE_STORE` is a folder that holds the stored originals of the practice cases, and only those: the original outputs and the states of the single steps, at their store keys under `$PRACTICE_ORIGINALS` (`harness/practice.py`). On Modal it is the volume `practice-<target>-<GPU type>-<code hash>`, which a CPU sandbox with the store's keys fills once for each prefix of originals, and which the script's sandbox mounts read-only. With `--local` each run gets a copy.
- A script can import `harness.gpu.bench`: the loader of a test with its warm-up, its timer, its output comparison and its single-step checks, with the limits of a test, against the originals in `$PRACTICE_STORE`. It loads a version of the code in the script's process, or in a worker process as an arm of a test runs. It works for every target.
- A script has 900 s (`SCRATCH_SECONDS`). An iteration may run any number of scripts: their GPU time counts toward the GPU cap.
- The scripts of a campaign share a home folder, with the compile caches of the kernel tools, that lasts for the whole campaign. On Modal the volume `scratch-<campaign id>` keeps it as one archive, which only the scratch sandbox mounts, and the campaign removes it when it ends. It holds only what the agent's scripts wrote.
- On Modal each script runs in a sandbox of its own, which ends when the script ends. The whole time of the sandbox, its start included, is paid, counts toward the GPU cap and goes to the spend records. With `--local` the script runs in a subprocess on this machine.

### Projects

A project is one large change that runs for up to 15 iterations (`STEPS_PER_PROJECT` in `harness/config.py`). `project "<name>" "<plan>"` opens one; one project is open at a time, and a new project closes the open one. Each later iteration is its next step and starts with the files that the last step ended with: the files of its last attempt. `checkpoint <kinds> "<what it did>"` runs the quick stage on those kinds and stores the files when every image is correct, whatever the time. A step that changed no code but ran a scratch run can store a checkpoint too: it stores the sentence, which holds what the step found, and runs no test. A change of a project is kept only by a full `test` that passes the normal rule. A kept test does not end the project: its commit is the new best, and the project goes on from it. A step with no correct checkpoint, and with no full test whose images are correct, fails; after three failed steps in a row (`PROJECT_MISSES`), or after 15 steps, the project is closed. `end-project "<why>"` ends it at once, and the rest of the session is an ordinary iteration. A project that ends with no kept test counts as one evaluation with no kept change, and a project with a kept test counts as none. Scratch runs work in a project step as in any other iteration, and each step records its scratch runs and their cost. The briefing shows the open project, its plan, its step and what each step did.

Before it stops, the agent writes a handoff for the next session with `handoff "<text>"`: what it did, what it found, what did not work and must not be checked again, and what it would do next. A handoff and a note have no limit on their length. An iteration with none stores the session's closing message in its place. Every briefing, a strategy session's too, shows the newest handoff, and `kb handoffs [<iteration>]` shows all of them, newest first, or one.

No person reads a session. When the session of an iteration ends with no verdict, no checkpoint and no open project (a strategy session: with no list), the harness resumes the same Claude Code session once (`--resume <session id>`) with a message that nobody will answer and that it should do the step it proposed now. The resumed part runs within the time and the caps of the iteration, its cost is counted, and the session log holds both results.

An agent session that fails before it runs a test, for example at a usage limit, is not counted. The campaign waits ten minutes and starts the next session.

### Strategy sessions

After every five evaluations in a row with no kept change (`STRATEGY_EVERY` in `harness/config.py`), and once at the start of a campaign that starts from an earlier best, an iteration is a strategy session. Its briefing says that small local edits are used up and counts how the recent attempts ended. The agent writes no code and runs no test or scratch run. It reads the profile, the attempts, the code and the web, and writes a ranked list of directions to `directions.md`: for each, what to change, where the time is, the expected gain, why earlier attempts did not do it, the risk and the number of iterations. `directions` checks the form of the list and stores it in the store, under `campaigns/<id>/strategy/<n>.md`, and `kb strategy` shows the lists. The briefing of every later iteration shows the latest list, and for each direction the attempts that named it with `direction <number>` and how they ended. Any session can store a new list the same way, for example to correct the list or drop a direction that failed: git ignores `directions.md`, so a test never commits it, and each iteration starts without it. A strategy session is no evaluation: the count of evaluations in a row with no kept change stays as it was. A later strategy session sees the earlier lists and what happened to each direction, and revises them.

### Single steps

A sampler of many steps makes small rounding differences larger, so a change that does the same math in another order can move the final output out of the allowed difference. Single steps show such a change for what it is. A target can offer them (`harness/adapter.py`): the starting state of a case, one step from a given state, the decode of a final state and the number of steps. `generate` must be the chain of these.

- An originals run also chains the single steps of the original code and stores the state before every step and the final state, each under its own key next to the original outputs. It checks that the decode of the final state is the original output.
- An evaluation job with `checks` (`harness/gpu/evaluate.py`) measures an arm, untimed, always against the original's stored states:
  - the step check: every step, each run from the original's state and compared with the original's next state. The error of a step is $\mathrm{rms}(c - o) / \mathrm{rms}(o - x)$, where $x$ is the given state, $o$ the original's result and $c$ the arm's. The bias is $|\mathrm{mean}(c - o)| / \mathrm{rms}(c - o)$.
  - the decode check: the decode of the original's final state, compared with the original output.
  - the loop check, on a few cases drawn at random after the last output: the arm's own output, compared with the decode of the chain of its own single steps. It shows what `generate` does that single steps do not, such as a step cache or fewer steps.

The outputs of a case are correct by one of two rules (`harness/verdict.py`). Every comparison is against the original code, never against the current best, so the error of all kept changes together stays under one limit.

- Rule A: every output is within the tight limits of its original.
- Rule B: the step error and the bias of the checked steps are within the step limits, the decode check is within the tight limits, the loop check is too when the case was drawn for it, and every output is within a loose backstop of its original.

A case with no stored states, code with no single steps, or a check that did not finish can pass only by rule A. A crash or a timeout inside a check fails no output: the check records the error.

`limits.json` holds the step limits of a GPU type next to its tight limits, and `harness calibrate` derives them (see `harness/calibration.py`). A target or GPU type without step limits uses rule A only, and its campaigns run no checks. With step limits, a test checks only the cases whose output is outside the tight limits, and the loop check runs on three of them. The quick stage, the early stop of the full stage and the verdict use the same rules. The agent sees the rule and the checks of each practice case, and only pass or fail of a hidden case.

### What a target provides

An adapter (`harness/adapter.py`) loads the code and makes the output of a case with `generate`. The output is any numpy array: an image for FLUX 3 Image Klein, the scores of the new tokens for a language model. The adapter also says:

- `difference`: how far an output is from its original, as the two numbers that the limits bound, `mean` and `worst`. The default compares images: the mean difference and the worst 16 x 16 spot, on the 0 to 255 scale.
- `output_file`: the file of an output for a person to look at. The default is a PNG image.
- `output`, `kind` and `limits_text`: the words of the target in the text that the agent reads. The defaults are those of an image model.
- `floor`: the smallest limits that calibration sets, on the scale of `difference`.
- the single steps, if it has them: for a language model a step can be a layer, and a state the hidden states between two layers.

`targets/flux3_klein/README.md` lists the 24 kinds of FLUX 3 Image Klein, and `targets/ming_image_02_design/README.md` the 7 kinds of Ming-Image-0.2-Design.

## Layout

- `harness/`: the harness. Nothing in it is specific to one model.
  - `harness/gpu/`: the part that runs on the GPU box. It has no Modal code.
- `targets/<name>/`: one model. `code/` is the starting code, `adapter.py` loads it, `runtime.json` names the GPU, the pinned packages and the kernel tools (`kernel_tools`: compilers and packages that the image installs after the pinned packages, without changing any of their versions; see `knowledge/kernels/tools.md`), `cases/practice.json` holds one practice prompt for each kind of input, `calibration/` holds the candidates that set the allowed difference, and `limits.json` holds that difference for each GPU type.
  - `targets/flux3_klein/`: FLUX 3 Image Klein.
  - `targets/ming_image_02_design/`: Ming-Image-0.2-Design, text to image in RGBA. Its images have an alpha channel, which the comparison counts like a color.
  - `targets/fake_llm/`: a tiny language model that runs on a CPU, for tests of the harness on a target that is not an image model. A case has a batch, prompt tokens and new tokens, the output is the float scores of the new tokens, and its four layers are its single steps. Its limits are set by hand below a reordering, and its step limits come from its calibration.
  - `targets/ergo/`: Amazon Ergo, a 64-layer mixture of experts. A test runs layers 2 and 3 on one B200.
  - `targets/qwen/`: Qwen 3.8 27B, 64 layers of gated attention and Gated DeltaNet. A test runs the whole model on one B200.
  - `targets/shared/`: code that targets share, which the harness ships with every target. `llm.py` is the adapter of a language model served as an engine serves it: a batch of prompts, then decode steps with a cache. A model's adapter names only its start code, its weights, its tokens and its memory budget. The harness core does not import it.
  - `targets/fake/`: a tiny model that runs on a CPU, for tests of the harness. It takes 8 steps from seeded noise, and it offers them as single steps. Its step limits come from its calibration, against hand-set pixel limits that a reordering leaves. It times an image by counting the pixels that it computes, so a time is the same on every run.
- `tests/`: run them with `.venv/bin/python -m pytest`.

## Commands

Install with `python -m venv .venv && .venv/bin/pip install -e ".[dev]"`. Each command takes `--target`. Add `--local --store <folder>` to run a fake target (`fake` or `fake_llm`) on this machine. A real target's hidden cases are in the store, at `targets/<name>/kinds/hidden.json`; a fake target keeps its own in the repository, in `targets/<name>/cases/hidden.json`. `--gpu` picks another Modal GPU type, and `--gpu B200:8` puts 8 of them in one sandbox, paid as 8. `--option NAME=VALUE` sets an option of the target, such as `--option layers=0-7` for a language model in `targets/shared/llm.py`; a run with options has its own originals and limits (the limits under the key `<gpu> <options>` of `limits.json`), and a campaign keeps the options it started with.

| Command | What it does |
| --- | --- |
| `harness weights` | Puts the weights on the Modal volume, at the Hub revision that the target's `runtime.json` pins. It passes `HF_TOKEN` when it is set, for a gated repository. |
| `harness originals` | Makes the original outputs, once for each GPU type. |
| `harness calibrate` | Runs the calibration candidates. `--write` saves the allowed difference to `limits.json`. For a target with single steps it also runs the single-step checks of each candidate and derives the step limits; `--write` saves them too when they separate the candidates, and `--write-steps` saves only them and keeps the pixel limits in the file. `--reuse <run id>` reports on an earlier run and runs nothing. `--attempt <group>:<attempt id>` adds a stored attempt of a past campaign as a candidate. |
| `harness submit --candidate <folder>` | Evaluates one folder of code by hand and prints the verdict. |
| `harness profile` | Profiles one output of each kind of the starting code, or of the folder given with `--candidate`, and prints the time of each stage. `--load` profiles the load of the model instead. |
| `harness campaign --gpu-dollars G --agent-dollars A --hours H --max-failures-in-a-row N` | Starts a campaign. The four caps are required. `--message "..."` adds your own instructions to every briefing. `--host` picks where it runs. `--start-from campaign/<id>` starts from the kept commits of an earlier campaign. |
| `harness campaign --resume <id>` | Continues a campaign from what the store holds, in a new folder or a new sandbox. `--folder` continues one in its folder on this machine. |
| `harness status --campaign <id>` | Prints the state, the attempts, the strategy sessions and projects, and the cost of a campaign, from the store. The counts go up to the last save; the attempts after it are counted apart. |
| `harness report --campaign <id>` | Prints what happened in a campaign, from the store: the outcomes, the time and the cost of an iteration, how the tests ended, the scratch runs, the rejected changes by their gain, the strategy sessions and the projects with their steps, the kept changes and the errors. It works on a campaign that is still running: it counts up to the last save, at the end of an iteration, and lists the runs of the iteration in progress apart. `--compare <other id>` adds the time per output of the two final bests, kind by kind. |
| `harness smoke --host <host>` | Runs one iteration of a campaign on the fake target with the real agent, and prints PASS or FAIL. It uses no GPU and needs a Claude login. Its store is a fresh folder, or `s3://$BENCH_S3_BUCKET/harness-smoke` with `--host modal-cpu`. Run it after a change to `harness/agent.py`, `harness/client.py`, `harness/hosts.py` or the briefing: the tests use a scripted agent, so they pass even when Claude Code cannot run the commands. |
| `harness stop --campaign <id>` | Ends the sandbox of a campaign. The iteration in progress is lost. |
| `harness export --campaign <id>` | Puts the kept commits on a branch `campaign/<id>` for review. |

`--host` sets where the campaign loop and the agent run. A later host is one more function in `harness/hosts.py`.

| `--host` | Campaign loop and agent | Evaluations |
| --- | --- | --- |
| `laptop` (default) | This machine. It must stay awake and online. | A fresh Modal GPU sandbox for each |
| `modal-cpu` | One Modal CPU sandbox, with the image of the target's GPU box and no GPU. The command starts it and returns, and the sandbox ends when the campaign ends. | A fresh Modal GPU sandbox for each, started from the CPU sandbox |

After every iteration a campaign saves its state, its commits and its sessions to the store, under `campaigns/<id>/`. For each iteration `sessions/<n>.json` holds Claude Code's result objects, one for each run of the session, and `sessions/<n>.transcript.jsonl` holds the whole stream of the session: what the agent wrote, its tool calls and their results. The transcript holds only what the agent saw, so nothing about a hidden case. Modal ends a sandbox after 24 hours at most, and `--resume` continues the campaign from the last saved iteration.

The agent works in the `workspace/` folder of the campaign. Its briefing is also the file `.harness/briefing.md` there, so the agent can read it again, for example after Claude Code has compacted the session. The agent reads the web with its search and fetch tools, and its shell runs in the Claude Code sandbox: it reads and writes only the workspace and reaches only the hosts in `SHELL_DOMAINS` in `harness/agent.py`.

- On the laptop, a campaign folder is in `/var/tmp/inference-campaigns/` on Linux and `/Users/Shared/inference-campaigns/` on macOS, or in the folder that `HARNESS_CAMPAIGNS` names.
- The CPU sandbox runs the image of the target's GPU box, without the GPU, so the agent reads the source of its packages and runs its `python`, `nvcc` and `g++` there. The harness runs in a Python of its own, in `/opt/harness-python`, so its packages change none of the image. A target with no GPU box, such as the fake target, gets a plain Python image.
- In the CPU sandbox, the harness runs as root and holds the keys. The agent runs as the user `agent`, which owns only the workspace: it cannot write the harness's files or read the harness's environment. Its Claude Code login is the Modal secret `claude-code`. Make it with `claude setup-token`, then `modal secret create claude-code CLAUDE_CODE_OAUTH_TOKEN=<the token>`.

## Compute

- Modal ($500 in credits): use for runs on one GPU. Runs on 8 GPUs use all the credits in a short time.
- AWS (large pool of credits): use for all work with 8 GPUs.

## Infrastructure

- Modal app `inference-testing`.
  - Volume `hf-cache`: keeps the weights between runs.
  - A run gets its keys from `.env` on this machine. The Modal secrets `inference-testing-hf` and `inference-testing-aws` exist, and the harness does not use them.
  - Secret `claude-code`: the Claude Code login of the agent, for `--host modal-cpu`.
- S3 bucket for run outputs, under the prefix `harness/`. `BENCH_S3_BUCKET` names it. It holds the hidden prompts, the original outputs, every attempt, every paid run and every campaign.
- Local keys are in `.env`, which git ignores.

## Where things live

- Features of the harness, and the ones it removed: [`FEATURES.md`](FEATURES.md).
- Bugs and future features: GitHub issues.
- Run results: S3.
- Notes and specs: Notion.
