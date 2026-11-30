# Features

Every feature of the harness on `main`: the ones it has now, and the ones it had and removed. A feature changes what the agent can do, what it is told, how its work is judged, or what the operator can do. Bug fixes, refactors and doc edits are left out.

Each entry names the commits that added it (short hash and date, and the merge commit when there is one) and the evidence that the history gives. "Not recorded" means the history gives none. To restore a removed feature, revert the commit that removed it, or read the commits that added it.

Campaign ids in the evidence are shortened to their last part: `063b` is `flux3_klein-20261128-171015-063b` (Fable 5.2 at high effort, 12 sessions, 7 kept changes), the run behind every merge of 2026-11-30.

## Current features

### The test and the keep rule

| Feature | What it is | Where | Added | Evidence |
| --- | --- | --- | --- | --- |
| Final measurement | When a campaign ends, the final best is measured against the starting code once more, with the hidden cases run several times. | `Campaign.finish` in `harness/campaign.py` | 4916409, 865e593 (2026-11-19) | not recorded |
| Load and warm-up cap | Load plus warm-up must stay under 900 s, so that work cannot move out of the timed part. | `load_warmup_cap_s` in `harness/verdict.py` | 9255ff0 (2026-11-19) | not recorded |
| Kinds of input | A target has kinds of input (one image size with one prompt length), each with one practice and one hidden case. FLUX 3 Image Klein has 24 kinds. | `harness/cases.py`, `targets/*/cases/practice.json` | f67e9d6, 30dae1b, 5a36df4 (2026-11-23) | not recorded |
| No kind more than 10% slower | A change is rejected when any kind is more than 10% slower, on the mean of its runs. | `worst_kind` in `harness/verdict.py` | f67e9d6 (2026-11-23) | not recorded |
| Compile cache between runs | Each arm starts with the kernels an earlier run compiled: one cache for the best's commit, one for the iteration. | `Campaign.caches` | b4aeb2a (2026-11-23) | B200 load of the best: 70 s to 54 s on one host, 56 s to 32 s on another |
| Short warm-up | In the full stage each shape gets one short call before its timed images (2 steps for FLUX 3 Image Klein). | `warm` in `harness/adapter.py`, `short_warmup` in `harness/gpu/evaluate.py` | 94dcc91 (2026-11-24) | not recorded |
| Early stop of the full stage | The full stage runs the named kinds first, then the smallest image first, and stops after the first kind at which the change can no longer be kept. | `early_stop` in `harness/verdict.py` | efc88d9 (2026-11-24) | Replay on the 27 attempts of campaign `0a87`: stops none of the 9 kept, all 18 rejected, after 14 of 24 kinds on average |
| Hidden cases stay hidden | The agent sees only pass or fail of a hidden case, and no error text after the first hidden case. | `Campaign.failure` | 4916409 (2026-11-19), efc88d9 (2026-11-24) | not recorded |
| `test` | One GPU run in two stages. The quick stage runs the practice prompt of the named kinds (`QUICK_REPEATS` = 3) and ends with no verdict when the code fails or an image is wrong. The full stage gives the verdict. | `.harness/bin/test`, `Campaign.test` | c411f86, 0d9c9ff (2026-11-24) | Before it, a check and a submit each started a sandbox and loaded both arms |
| Profile comparison in each test | After the quick stage each arm makes one profiled image of the first named kind; the answer shows the two profiles side by side, and `kb profile <test id>` shows them again. | `harness/profiler.py` | 09d7e72, 9d3b1ff, 2d10c89 (2026-11-24) | not recorded |
| Peak memory rule | A change is rejected when its peak GPU memory is more than 25% above the best's. | `more_memory` in `harness/verdict.py` | a9dc3d0 (2026-11-25) | Campaign `c2b3`: a kept edit raised peak memory from 24 to 71 GiB, after which no edit could get a verdict |
| Repeated, alternating timed runs | Each hidden prompt runs 4 times in a row in each arm, the arms in turn, with the first arm alternating between runs and between kinds. | `TIMED_PASSES` in `harness/config.py` | 515d0a6, 9fd17b7, 02a30d0; merge 9c60599 (2026-11-30) | `063b`: about 3% noise per kind with one run; A/A run on the B200: the first image after a warm-up ran 1.2% faster. Issue 42 |
| Keep bar from measured noise | A change is kept when its mean gain over the kinds is more than 2.5 times its uncertainty (from the spread of the runs in the same test) and at least 0.2%. The early stop uses the same bar. | `noise_z`, `min_effect`, `needed` in `harness/verdict.py` | f4bf3d6; merge 9c60599 (2026-11-30) | `063b`: the 1% bar rejected gains of +0.3% to +0.5%. A/A back-test: bar about 0.45%, null keep rate 0.8%. Issue 42 |
| No gain from repeated prompts | A change whose later runs of a hidden prompt gain more than the first run, beyond noise, is rejected (for example a cache of a prompt's results). | `harness/verdict.py` | 800a3c8; merge 9c60599 (2026-11-30) | Follows from timing each prompt several times. Issue 42 |
| Uncertainty in answers and report | The test's answer and `harness report` show each gain with its uncertainty and the gain a kept change needed. | `Campaign.test`, `harness/report.py` | 4303828; merge 9c60599 (2026-11-30) | Issue 42 |
| Stored test answers | Each test and checkpoint stores its answer as `answer.txt`, and `kb test <id>` shows it again. | `harness/kb.py` | c8f79e0; merge e16b83c (2026-11-30) | `063b`: sessions dug per-kind timings out of `.harness/answers` and the transcripts. Issue 75 |

### The image check

| Feature | What it is | Where | Added | Evidence |
| --- | --- | --- | --- | --- |
| Pixel limits against the original | Every image is compared with the image of the original code, never the current best: mean difference and worst 16 x 16 spot, with limits per GPU type from calibration. | `harness/compare.py`, `targets/*/limits.json` | 9255ff0 (2026-11-19) | not recorded |
| Calibration | `harness calibrate` runs candidate changes (harmless, reorderings, lossy, cheats) and derives the allowed difference. `--reuse` reports on an earlier run. | `harness/calibration.py`, `targets/*/calibration/` | 9255ff0, 9cefad9, 89df7d6 (2026-11-19) | FLUX 3 Image Klein on the B200 is set to bit-identical changes only (59b415b, 2026-11-20) |
| Single steps of a target | A target can offer `start`, `step`, `decode` and the number of steps; `generate` must be their chain. The fake target and FLUX 3 Image Klein offer them. | `harness/adapter.py` | fb1d891 (2026-11-25); FLUX: ff9441f, merge 468c90f (2026-11-25) | not recorded |
| Stored states of the original | An originals run stores the original's state before every step and checks that the decode of the final state is the original image. | `harness originals` | 76baea7 (2026-11-25) | not recorded |
| Step, decode and loop checks | Untimed checks of an arm against the original's states: every step, the decode of the final state, and on a few random cases the arm's image against the chain of its own steps. Only cases outside the tight pixel limits are checked. | `harness/gpu/evaluate.py`, `harness/checks.py` | d344f33; eba9d8a, merge fadf54b; ca20786, merge 468c90f (2026-11-25) | Run `20261125-steps`: the last step tells rounding from a lossy change most clearly, and a random draw of steps made the outcome depend on the draw |
| Rule B | An image outside the tight pixel limits is still correct when its single steps pass the step limits, the decode and loop checks pass, and it is within a loose backstop. The briefing explains it when the target has step limits. | `harness/verdict.py`, `CORRECT_BY_STEPS` in `harness/briefing.py` | 31e0687, 3e8d4e2, 54d1833, 6939119; merge fadf54b (2026-11-25) | not recorded |
| Step limits | `limits.json` holds step limits next to the pixel limits; `calibrate --write` or `--write-steps` derives them, and `--attempt` adds a stored attempt as a candidate. FLUX 3 Image Klein's B200 step error limit (0.17) is set by hand. | `harness/calibration.py`, `targets/*/limits.json` | a38d27f, 99a6fae, 880070d, merge fadf54b; a7d5f54, merge 468c90f (2026-11-25) | Run `20261125-steps`: reorderings up to 0.151, lossy candidates from 0.246 |

### The session loop

| Feature | What it is | Where | Added | Evidence |
| --- | --- | --- | --- | --- |
| Campaign loop | Iterations of agent sessions with four required caps: GPU dollars, agent dollars, hours, and evaluations in a row with no kept change. | `harness campaign`, `harness/campaign.py` | 4916409, 2d97c58 (2026-11-19); `--max-failures-in-a-row` name 26ea85c (2026-11-20) | not recorded |
| Briefing | A page at the start of each session: the rules, the commands, the kinds, where things stand, the profile, recent attempts, the GPU fact card, the knowledge base index and the target's notes. | `harness/briefing.py`, `targets/*/agent_notes.md` | 4722ff3 (2026-11-19) | not recorded |
| Special note | `note "<text>"` adds an observation to the last attempt of the session. | `.harness/bin/note` | 4916409 (2026-11-19) | not recorded |
| Failed sessions not counted | A session that fails before it runs a test (for example at a usage limit) does not count; the campaign waits 10 minutes (`RETRY_S`). | `harness/campaign.py` | 9fb6313 (2026-11-24) | Before, 20 such sessions in a few minutes ended a campaign (id not recorded) |
| Nobody answers | The briefing says that no person reads the session, that the next session remembers only what a command stored, and that a session never ends with a question or a proposal. | `ALONE` in `harness/briefing.py` | 54163be (2026-11-27) | Campaign from 468c90f: 14 of 46 working iterations ended within a minute with a question or proposal |
| Nudge | A session that ends with no verdict, no checkpoint and no open project is resumed once with a message to do the step it proposed now. | `Campaign.nudge`, `NUDGE_MIN_S` | 2d7e6f4 (2026-11-27) | "In the last campaign the agent often ended a session with a proposal and no work" (id not recorded) |
| Whole session transcript | The agent's whole stream goes to `sessions/<n>.transcript.jsonl` in the store. | `harness/agent.py` | 4effb3b (2026-11-27) | Before, a session could be read only by its closing message |
| Handoff | `handoff "<text>"` stores a note for the next sessions, with no length limit. The briefing shows the newest; `kb handoffs` shows all. With none, the session's closing message stands in. | `.harness/bin/handoff`, `harness/kb.py` | ed77e9f (2026-11-27); b86db54, 2c76453, merge 8d7f85c (2026-11-30) | A campaign repeated the same dead-end check in four sessions (id not recorded); `063b`: handoffs over 2,000 characters refused in every session |
| Agent model and effort | The agent runs on `AGENT_MODEL` (Fable 5.2 with a 1M-token context) at `AGENT_EFFORT` high, unless `--model` names another. | `harness/config.py` | d37350f (2026-11-28); 1M context a8e1e17, merge 8d7f85c (2026-11-30) | Campaigns `fc76`, `8e65`, `0562` ran on Claude Code's default (Sonnet 5.5); `063b` had 15 compactions of 68 to 103 s at 200k. Issue 73 |
| A session goes on after a verdict | A verdict does not end the session: after a kept test the commit is the best; after a rejected test the files stay, not committed. Each test with a verdict is its own attempt. An iteration counts as one failure when it has no kept test. | `Campaign.test`, `Campaign.iteration` | 4b7bfa4; merge 8d7f85c (2026-11-30) | `063b`: sessions 2 to 4 stopped after one kept test, and the next sessions spent 23 of 94 minutes re-orienting. Issue 73 |
| Unfinished attempt | Files that no attempt holds at the end of a session are stored as an attempt with the verdict `unfinished`. | `Campaign.keep_unfinished` | 57bdb6f (2026-11-24), 4b7bfa4 (2026-11-30) | The next step of a project starts from them |
| Session time bounds | A session ends after 3 hours (`ITERATION_S`), or 10 minutes (`GRACE_S`) after the hours of the campaign are used. No turn limit. | `harness/config.py` | 4916409 (2026-11-19); d3d122f, merge 8d7f85c (2026-11-30) | Issues 57 and 73 |
| Briefing as a file | The briefing is also `.harness/briefing.md` in the workspace. | `FILE` in `harness/briefing.py` | 683fff9; merge 8d7f85c (2026-11-30) | `063b`: the agent read its briefing back with sed from `../sessions/` after compactions |

### Projects and directions

| Feature | What it is | Where | Added | Evidence |
| --- | --- | --- | --- | --- |
| How to choose a change | A briefing section: start from the profile, then the knowledge base and the web, vary the kind of change, and use a project for large changes. | `INSTRUCTIONS` in `harness/briefing.py` | c01292e, merge 30a8837 (2026-11-19); ec138f2 (2026-11-25) | not recorded |
| Strategy sessions | After every 5 evaluations in a row with no kept change (`STRATEGY_EVERY`), and once at the start from an earlier best, a session writes no code and stores a ranked list of directions with `directions`. `kb strategy` shows the lists. | `harness/strategy.py`, `.harness/bin/directions` | 0456662 (2026-11-25) | The last campaigns made edits under 1% until 20 failures in a row stopped them (ids not recorded) |
| Directions in every briefing | The latest list is in every briefing, with the attempts and projects that named each direction (`direction <number>`) and how they ended. | `Campaign.plan`, `.harness/bin/direction` | a39b15f, ec138f2 (2026-11-25) | not recorded |
| Any session can store directions | `directions` works in any session; git ignores `directions.md`. | `harness/campaign.py` | 1239a89; merge 8d7f85c (2026-11-30) | `063b`: corrections to the list lived only in handoffs, and a dead direction stayed on the list |
| Projects | `project "<name>" "<plan>"` opens one change of up to 15 iterations (`STEPS_PER_PROJECT`). Each later session is its next step and starts from the last step's files. Closed after 3 failed steps in a row (`PROJECT_MISSES`) or 15 steps. | `.harness/bin/project` | 7a9369c (2026-11-25) | The agent barely used `continue` and its four steps for larger changes |
| `checkpoint` | Stores a step's files after a quick stage in which every image is correct, however slow. A step with no code change but a scratch run stores only its sentence. | `.harness/bin/checkpoint` | 7a9369c (2026-11-25); scratch-only step 54163be (2026-11-27) | No project was opened in the campaign from 468c90f |
| A new project closes the open one | Opening a project closes the open one, which counts as one evaluation with no kept change. | `Campaign.start_project` | af8981a; merge d3fb7a7 (2026-11-30) | Loosens the one-project rule in place of keeping `abandon`. Issue 76 |
| A project goes on after a kept test; `end-project` | A kept test does not close a project; one with a kept test counts as no failure. `end-project "<why>"` ends it, and the rest of the session is an ordinary iteration. | `.harness/bin/end-project` | 4b7bfa4; merge 8d7f85c (2026-11-30) | `063b`: session 2 wrote "NEXT (project open, step 2)", and the kept test closed the project |

### Scratch runs

| Feature | What it is | Where | Added | Evidence |
| --- | --- | --- | --- | --- |
| `scratch` | Runs one Python script of the agent on a GPU of the campaign's type, isolated like an arm (unprivileged user, no secrets, no network on Modal). Files written to `$SCRATCH_OUT` come back. Paid from the GPU budget. | `.harness/bin/scratch`, `harness/gpu/scratch.py` | 6e0cb6d, afa0a0f, 929632f, 5672a6c; merge 7019fd2 (2026-11-25) | not recorded |
| Package source hint | The briefing says a script can print the source of the installed packages. | `SCRATCH` in `harness/briefing.py` | 54601f9 (2026-11-27) | The agent gave up on Triton's Gluon API because a docs URL returned 404 |
| Lasting scratch home | The scripts of a campaign share a home folder with the compile caches, kept on the Modal volume `scratch-<campaign id>` as one archive and removed when the campaign ends. | `harness/runners.py` | a9a6183, e54ec6e, dab2a9e (2026-11-29) | Campaign `063b` lost its caches each time the sandbox ended. Issue 66 |
| One sandbox per script | Each script gets its own sandbox, which ends with the script. | `harness/runners.py` | e54ec6e (2026-11-29) | `063b`: paid 15,461 s of B200 for 45 scripts that ran 6,326 s |
| No cap per iteration, 900 s per script | Any number of scripts per session; each has 900 s (`SCRATCH_SECONDS`). | `harness/config.py` | aa62625; merge fd2093f (2026-11-30). Earlier limits: 120 s (afa0a0f), 300 s (e6c7bb7, 2026-11-28) | `063b`: one session used 8 of 8 runs, two runs took 243 and 245 of 300 s. Issue 74 |
| Whole output in files | Up to 4 MB of each stream goes to `.harness/scratch/<run>.stdout` and `.stderr`. | `harness/campaign.py` | 0ae0ae7; merge fd2093f (2026-11-30) | `063b`: the agent wrote its own logging because stdout showed only the last 8000 characters. Issue 74 |
| The best's code | The current best's files are in `../best` (`$BEST_CODE`). | `harness/gpu/scratch.py` | 4021664; merge fd2093f (2026-11-30) | `063b`: the agent kept a copy of the best by hand. Issue 74 |
| Practice originals | `$PRACTICE_STORE` holds the original images and step states of the practice cases only, on a read-only volume filled once by a CPU sandbox, not paid as GPU time. | `harness/practice.py`, `harness/runners.py` | 404c9d5, bd4283f; merge fd2093f (2026-11-30) | `063b`: the agent could not check rule B outside a paid test. Issue 74 |
| `harness.gpu.bench` | The loader, warm-up, timer, image comparison and step, decode and loop checks of a test, for a script. | `harness/gpu/bench.py` | 319f160; merge fd2093f (2026-11-30) | `063b`: about 1,900 lines of scratch scripts rebuilt harness pieces. Issue 74 |
| What a scratch run has, as facts | The briefing lists what a run has and where, and names no procedure. | `SCRATCH` in `harness/briefing.py` | cbc7a73; merge fd2093f (2026-11-30) | `063b`: bit-for-bit advice cost sessions (30 minutes matching layer-norm bits). Issue 74 |

### What the agent can see

| Feature | What it is | Where | Added | Evidence |
| --- | --- | --- | --- | --- |
| Knowledge base and `kb` | `kb index`, `show`, `search` over `knowledge/`, and `kb attempts [<sql>]` and `kb diff` over past attempts. Later: `kb profile` (2d10c89), `kb strategy` (0456662), `kb test` (c8f79e0), `kb handoffs` (2c76453), the `rule_b_cases` column (6939119). | `harness/kb.py` | 9255ff0 (2026-11-19) | not recorded |
| Hardware and model pages | `knowledge/hardware/b200.md` (with the fact card the briefing shows) and `knowledge/models/flux-3-image-klein.md` (with the calibration table). | `knowledge/` | f0ab025, 627b55b; merge 2ae7f71 (2026-11-19) | not recorded |
| Kernel tools pages | What Triton, CUDA C++, NVRTC, the CuTe DSL, quack and FlashAttention 4 can do, with examples tested in scratch runs, and the measured B200 limits. | `knowledge/kernels/` | 7520852, 25b6252 (2026-11-28) | not recorded |
| Message from the operator | `campaign --message "..."` shows the operator's text in every briefing. | `harness/cli.py`, `harness/briefing.py` | 36c3576 (2026-11-20) | not recorded |
| Budget and time in the briefing | The briefing shows the GPU budget used, the cost of the last run, the hours used and when the session ends, and says the harness ends the campaign, so the agent need not ration work. | `standing` in `harness/briefing.py` | 4722ff3 (2026-11-19); 81c7c45 (2026-11-28); d3d122f (2026-11-30) | Campaign `0562`: the agent abandoned two projects for the budget. Issue 67 |
| Full profiles of the best on every kind | The first test or checkpoint on a best profiles it on every kind: every stage (each step of FLUX 3 Image Klein), operation and kernel, with its stage. The briefing shows one line per kind; `.harness/profiles/<kind>.txt` and `.json` hold the whole profile. | `harness/profiler.py`, `harness/gpu/torch_profile.py` | 438df63, 1c8673d, 59a71e0, f233119; merge e16b83c (2026-11-30). First profile of the best: 4916409 (2026-11-19) | `063b`: a kind-1 profile of 15 kernels hid a slow fallback on 14 of 24 kinds (+3.2%). Issue 75 |
| The web, and what only the web has | The agent has WebSearch and WebFetch, and its shell reaches a fixed list of hosts. The briefings say that how others run this model is only on the web. | `TOOLS`, `SHELL_DOMAINS` in `harness/agent.py` | c94761a, merge 30a8837 (2026-11-19); 8f165d3 (2026-11-29) | `063b` and both Sonnet campaigns with transcripts made no web call |

### Tools and images

| Feature | What it is | Where | Added | Evidence |
| --- | --- | --- | --- | --- |
| Headless Claude Code in the workspace | The agent is Claude Code with a fixed set of tools, a sandboxed shell, and the harness's commands in `.harness/bin/`. | `harness/agent.py` | 632da75, 808be9d (2026-11-19) | not recorded |
| Workspace | A git folder that starts from the target's starting code; `scratch/` and `directions.md` are git-ignored. | `harness/workspace.py` | c06e31d (2026-11-19) | not recorded |
| A git that works in the sandbox | `.harness/bin/git` reads no settings from the home folder. | `install_commands` in `harness/agent.py` | a601d8d (2026-11-20) | not recorded |
| Kernel tools in the GPU image | A runtime lists `kernel_tools` installed in layers after the pinned packages, without changing any version. FLUX 3 Image Klein gets nvcc, the CuTe DSL, quack, FlashAttention 4, Nsight Compute, cuobjdump, nvdisasm and the CUTLASS headers. | `targets/*/runtime.json`, `harness/runners.py` | 7e17996, 0ecf8aa, e75dde3, 005c7d7, 0637c11, 8fb0832 (2026-11-28); no merge commit | B200 scratch run: a SiLU quantizer at 72 us against a 28 us floor, with no counters to tell why |
| Package sources and compilers on the agent's machine | With `--host modal-cpu`, the agent's sandbox runs the target's GPU image without the GPU: `python`, the package sources, `nvcc` and `g++`. | `harness/hosts.py`, `machine` in `harness/briefing.py` | e4b1ce3, ccfd844; merge e16b83c (2026-11-30) | `063b`: sessions pip-downloaded quack-kernels twice and fetched CUDA wheels to run nvcc. Issue 75 |

### Operator commands

| Feature | What it is | Where | Added | Evidence |
| --- | --- | --- | --- | --- |
| `harness weights`, `originals`, `submit` | Put weights on the Modal volume, make the original images per GPU type, evaluate one folder by hand. Common flags: `--kinds`, `--groups`, `--hidden-cases`, `--release-memory`, `--local`, `--store`, `--gpu`. | `harness/cli.py` | 9255ff0 (2026-11-19) | not recorded |
| `harness profile` | Profiles the starting code, or a folder of code with `--candidate`; `--load` profiles the model load with a stack sampler. | `harness/cli.py`, `harness/gpu/stacks.py` | 3bb67f9 (2026-11-19); c360b97, 0dec125, 18b3842 (2026-11-24) | cProfile showed 118 s of work in a 42 s load |
| `harness export` | Puts the kept commits of a campaign on a branch `campaign/<id>`. | `harness/export.py` | 4f7fb8e (2026-11-19) | not recorded |
| `campaign --model`, `--max-iterations` | The agent's model, and a stop after N iterations with no final measurement. | `harness/cli.py` | 2d97c58 (2026-11-19) | not recorded |
| Store, `status`, `--resume` | The campaign saves its state, workspace bundle and sessions to the store after every iteration; `status` prints it and `--resume` continues it. | `Campaign.backup`, `harness/cli.py` | 1ff0994 (2026-11-23) | not recorded |
| `--host modal-cpu` and `harness stop` | The loop and the agent run in a Modal CPU sandbox; `stop` ends it. | `harness/hosts.py` | 91e90c8, 9272875 (2026-11-23) | not recorded |
| `--start-from` | A campaign starts from the kept commits of an exported branch, and skips a patch the starting code already has. | `harness/workspace.py` | 18cda88 (2026-11-23); 24346e5 (2026-11-25) | Issue 50 |
| CPU cores for the GPU sandbox | A target can request CPU cores for its GPU sandbox; FLUX 3 Image Klein asks for 8. | `harness/runners.py`, `targets/flux3_klein/runtime.json` | 86d2ed8, 281533a (2026-11-23) | not recorded |
| `harness report` | What happened in a campaign: outcomes, time and cost per iteration, test endings, scratch runs, rejected gains, strategy sessions and projects, kept changes, errors. `--compare` compares two final bests. | `harness/report.py` | 7411d88 (2026-11-25); 5fe1068, 7540afc (2026-11-25) | not recorded |
| `harness smoke` | One iteration on the fake target with the real agent; prints PASS or FAIL. | `harness/smoke.py` | 8a04a42 (2026-11-25) | The tests use a scripted agent, so they pass when Claude Code cannot run the commands. Issue 33 |
| Fake target | A tiny CPU model for tests of the harness, with single steps and a clock that counts computed pixels. | `targets/fake/` | 9255ff0 (2026-11-19); fb1d891 (2026-11-25); c6bebcd (2026-11-24) | Timing-dependent tests failed now and then. Issue 43 |

### Safety and budget

| Feature | What it is | Where | Added | Evidence |
| --- | --- | --- | --- | --- |
| Arms run as an unprivileged user | The code under test runs without the harness's secrets, as the user `nobody` when the harness is root, with nothing about hidden cases in its sandbox. | `harness/gpu/` | 9255ff0 (2026-11-19) | not recorded |
| Agent sandbox | The agent reads and writes only the workspace; reads of the repo, keys and Claude settings are denied. | `settings` in `harness/agent.py` | 632da75 (2026-11-19) | not recorded |
| Fixed environment | The agent's session gets only a fixed list of environment variables. | `KEPT` in `harness/agent.py` | 896405d, merge 30a8837 (2026-11-19) | A key with an unknown prefix reached the agent's shell |
| Agent as its own user | When the harness is root, the agent runs as `HARNESS_AGENT_USER`, which owns only the workspace. | `harness/agent.py`, `harness/hosts.py` | 9b5a52f (2026-11-23) | not recorded |
| Private local store | A new local store folder is readable by its owner only. | `harness/store.py` | de41244 (2026-11-25) | not recorded |
| Campaign ends when the budget cannot pay for an iteration | The campaign stops when what is left of the GPU budget is less than the mean cost of an iteration. | `Campaign.stop_reason` | 81c7c45 (2026-11-28) | Campaign `0562` went on to iteration 19 at $9.48 of $9.50. Issue 67 |
| GPU commands refuse when the budget or time is used | `test`, `checkpoint` and `scratch` run nothing once the GPU budget does not pay for one more run like the last, or the hours are used; they tell the agent to write its handoff. | `Campaign.spent`, `Campaign.ending` | d3d122f; merge 8d7f85c (2026-11-30) | `063b` overshot its $40 cap by $3.82. Issues 57 and 73 |

## Removed features

| Feature | What it was | Added | Removed | Reason given |
| --- | --- | --- | --- | --- |
| vLLM benchmark harness | The repo's first project: a benchmark harness for vLLM with YAML configs. | 9481817 and others (2026-10-25) | 62b2494 (2026-11-19) | The harness is rebuilt from an empty repo as a general-purpose optimization loop. |
| torch.compile page | A knowledge page on torch.compile and CUDA graphs. | 054c2a8 (2026-11-19) | 183bd68 (2026-11-19), merge 2ae7f71 | The agent reads library docs on the web; the page was written from the PyTorch 2.15 docs, and the code pins 2.11. |
| Median bar with a confidence interval, guard cases | Kept a change when the median time per image fell by at least 3% with a bootstrap interval above zero; no verdict when timings were too noisy; guard cases could be at most 5% slower. | 9255ff0, 865e593 (2026-11-19) | f67e9d6 (2026-11-23) | Replaced by kinds of input. No other reason recorded. |
| Wild cases | Hidden cases with the image sizes and prompt lengths of real requests, with a report per size. | fa0bf90 (2026-11-20) | f67e9d6 (2026-11-23) | Replaced by kinds of input. No other reason recorded. |
| Separate `check` and `submit` | `check` ran the files on the practice prompts; `submit` evaluated the last commit fully. | 632da75, 4916409 (2026-11-19) | 0d9c9ff (2026-11-24), replaced by `test` | Each started a sandbox and loaded both arms. `harness submit` stays as an operator command. |
| Per-target verdict rule | A target could loosen the keep rule with `rule.json`; the fake target used a loose rule and gate. | 2d97c58 (2026-11-19); d071bfb, ac7e695 (2026-11-24) | 0fb3eb6 (2026-11-24); 6cdaf22 (2026-11-25) | The fake model's time repeats on every run, so it needs no loose rule; then no target had a `rule.json`. Issue 46. |
| Step check on a few random steps | The step check ran on a few steps drawn at random. | d344f33 (2026-11-25) | ca20786 (2026-11-25), merge 468c90f | Run `20261125-steps`: the outcome of a test depended on the draw. |
| Profile of a new best on one kind | Each new best was profiled on one kind, in its own run or by reusing the kept test's candidate profile. | 4916409 (2026-11-19); 535aa04 (2026-11-25) | 59a71e0 (2026-11-30), merge e16b83c | `063b`: the kind-1 profile hid a slow fallback on 14 of 24 kinds. |
| Kept scratch sandbox | One Modal sandbox served the scripts of an iteration and ended after 90 s idle (`SCRATCH_IDLE_S`). | afa0a0f (2026-11-25) | e54ec6e (2026-11-29) | `063b` paid 15,461 s of B200 for 6,326 s of scripts; the cost was least with no idle time. |
| Scratch example and bit-for-bit advice | The scratch section of the briefing showed an example script and told the agent to check a kernel bit for bit. | 5672a6c (2026-11-25) | cbc7a73 (2026-11-30), merge fd2093f | `063b`: sessions spent time matching bits (30 minutes on layer-norm bits). Issue 74. |
| Cap of scratch runs per iteration | At most 8 scratch runs per iteration (`SCRATCH_RUNS_PER_ITERATION`). | afa0a0f, 929632f (2026-11-25) | aa62625 (2026-11-30), merge fd2093f | Scratch spend already counts toward the GPU budget; one session used 8 of 8. Issue 74. |
| `continue` and the multi-step change | `continue <attempt id>` resumed an unkept attempt as one change of up to 4 attempts (`STEPS_PER_CHANGE`). | 57bdb6f (2026-11-24) | fe211e0 (2026-11-30), merge d3fb7a7 | `063b` used it 0 times; projects do this work. Issue 76. |
| `test --quick` | Ran the quick stage only, on files not committed. | 0d9c9ff (2026-11-24) | 87a7fbb (2026-11-30), merge d3fb7a7 | `063b` used it 0 times. Issue 76. |
| `abandon` | `abandon "<reason>"` stored the project's files as `abandoned`, closed it and ended the iteration. | 32d013f (2026-11-25) | fba6b8a (2026-11-30), merge d3fb7a7 | `063b` used it 0 times; a new project closes the open one. Issue 76. |
| Techniques page | `knowledge/techniques.md`: reported techniques from other models. | 2abb09a (2026-11-19), merge 2ae7f71 | 81dc527 (2026-11-30), merge d3fb7a7 | `063b` read it once in 12 sessions. Issue 76. |
| Quick stage stop for a slower candidate | The quick stage ended a test with no verdict when the change was more than 1% slower over the named kinds. | c411f86, 0d9c9ff (2026-11-24) | d10add7 (2026-11-30), merge 9c60599 | `063b`: it fired once, at 1.2% slower, on noise; two timed runs cannot measure the noise. Issue 42. |
| Fixed 1% keep bar | A change was kept when the mean time over the kinds fell by at least 1%, from one timed run per prompt. | f67e9d6 (2026-11-23) | f4bf3d6 (2026-11-30), merge 9c60599 | `063b`: it rejected real gains of +0.3% to +0.5%, while unchanged kinds moved by up to 3%. Issue 42. |
| Turn limit | The agent had at most 150 turns per session (`--max-turns`). | 632da75 (2026-11-19) | d37d380 (2026-11-30), merge 8d7f85c | `063b`: sessions reached 93 turns with one test each; the dollar cap and deadline bound a session. Issues 57, 73. |
| Length caps of handoffs and notes | A handoff had at most 2,000 characters (`HANDOFF_CHARS`) and a note 600. | 4916409 (2026-11-19, note); ed77e9f (2026-11-27, handoff) | b86db54 (2026-11-30), merge 8d7f85c | `063b`: long handoffs and notes were refused, and each rewrite dropped measurements. Issue 73. |
| Five handoffs in the briefing | The briefing showed the handoffs of the last 5 iterations (`HANDOFFS_SHOWN`). | ed77e9f (2026-11-27) | 2c76453 (2026-11-30), merge 8d7f85c | With no length limit, five could fill most of the briefing. Issue 73. |
| Directions only in a strategy session | `directions` was refused outside a strategy session. | 0456662 (2026-11-25) | 1239a89 (2026-11-30), merge 8d7f85c | `063b`: corrections lived only in handoffs, and a dead direction stayed on the list. Issue 73. |
| Cap of tests per iteration | At most 4 checks (`CHECKS_PER_ITERATION`), then 4 tests (`TESTS_PER_ITERATION`), per iteration. | bdc99cb (2026-11-20); 0d9c9ff (2026-11-24) | 221a080 (2026-11-30), merge 8d7f85c | A session that goes on after a verdict needs more; the GPU budget bounds the tests. Issue 73. |
| A verdict ends the session | After `submit` (later a full `test`) gave a verdict, the iteration was over (180 s of grace to add a note). | 4916409 (2026-11-19) | 4b7bfa4 (2026-11-30), merge 8d7f85c | `063b`: sessions 2 to 4 stopped after one kept test, and the next sessions spent 23 of 94 minutes re-orienting. Issue 73. |
| A kept test closes the project | A project ended with its first kept test. | 7a9369c (2026-11-25) | 4b7bfa4 (2026-11-30), merge 8d7f85c | `063b`: session 2 planned step 2 of an open project, and the kept test closed it. Issue 73. |
