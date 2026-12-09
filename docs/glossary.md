# Glossary

| Term | Meaning |
| --- | --- |
| target | One model: a folder under `targets/` with its starting code, adapter, cases and limits. `--target` names it. |
| kind | One value of a target's parameters, such as an image size with a text length and a number of images per call, or a batch with token counts. Each kind counts by its share of the workload in a verdict. |
| workload | The traffic a campaign serves: its kinds and the share of each, in `targets/<name>/workloads/<workload>.json`. The `default` workload has the kinds of `cases/practice.json`, all with the same share. Each workload has cases of its own. |
| case | One input of a kind: a prompt, a seed and the parameters. |
| practice case | A case the agent sees and tests on. One per kind, in `targets/<name>/cases/practice.json`, or `cases/<workload>/practice.json` for a workload other than the default. |
| hidden case | A case the agent never sees. One per kind, in the store at `targets/<name>/kinds/hidden.json`, or `kinds/<workload>/hidden.json`; a fake target keeps its own in `cases/hidden.json`. The same set is `kinds/` as a store key and `cases/` as a repository folder. The verdict uses them. |
| originals | The outputs of the starting code on every case, made once per GPU type by `sinter originals`. Every comparison is against them. |
| starting code | The target's `code/` folder. A campaign edits a copy; the folder itself makes the originals. |
| arm | One version of the code, loaded in its own worker process during an evaluation: `original` (the starting code), `best` or `candidate`. |
| one arm | The default mode of a test: only the candidate is loaded and timed, and its times are set against stored times of the best on the same GPU, with an allowance for drift. See [How it works](how-it-works.md#one-arm-and-two-arms). |
| two arms | The mode of `--two-arms`: the best and the candidate are loaded side by side and timed in turns, so that a drift moves both alike. It needs GPU memory for two copies of the model. |
| stored times | The runs of the best of each kind, its practice times and its peak memory, in the store under `times/`, that a test in one arm compares with. |
| best | The code that a candidate must beat: the starting code, or the last kept commit of the campaign. |
| candidate | The code under test, set against the best. |
| test | The agent's command that evaluates its workspace against the best, in two stages. `submit` is the operator's version. |
| quick stage | First stage of a test: the practice cases of the named kinds, three times each, with no verdict. |
| full stage | Second stage of a test: every kind on its hidden case, timed, then the verdict. |
| submit | `sinter submit --candidate <folder>`: the operator's test of a folder against the starting code (or `--best`), on every case, with no early stop. |
| look | One check of the measured gain against the bar of the keep rule. The bar rises with each look; a test takes a second look when the first is undecided. |
| keep rule | The rule that keeps a change: every output correct, faster beyond noise, no kind much slower, no gain from repeated cases, memory within 25% of the best. See [How it works](how-it-works.md#the-keep-rule). |
| calibration | `sinter calibrate`: runs harmless, harmful and cheating candidates to set the limits. |
| limits | The allowed difference from the originals, per GPU type, in `limits.json`: the tight limits, and for a target with single steps the step limits. |
| single steps | A target's start, step and decode functions. They let a change that reorders float math pass by its steps (rule B) when its final output drifts. |
| campaign | One run of the loop on a target, with caps on GPU dollars, agent dollars, hours and failures in a row. `sinter campaign` starts it. |
| session | One turn of the campaign loop: one headless Claude Code session of up to 3 hours, in which the agent makes many edits, scratch runs and tests. A kept test becomes the new best. |
| project | One large change over up to 15 sessions, opened with `project`. |
| strategy session | A session that writes a ranked list of directions instead of code. It runs after five evaluations in a row with no kept change, and at the start of a campaign that starts from an earlier best. |
| scratch run | `scratch <script.py>`: one agent script on the campaign's GPU, with no verdict and no attempt. |
| warm session | The process of a campaign that runs its warm scripts (`scratch` without `--cold`) one after another on a GPU machine, and keeps what they set up and the weights they read. |
| store | Where results live: a folder or `s3://<bucket>/<prefix>`, named by `--store` or `HARNESS_STORE`. It holds hidden cases, originals, attempts and campaigns. |
| host | Where the campaign loop and the agent run: `laptop` (this machine) or `modal-cpu` (`--host`). |
| GPU machine | A machine with NVIDIA GPUs where the loop, the agent and every GPU run go, the default. `--modal` sends the GPU runs to Modal. |
| checkpoint | `checkpoint <kinds> "<what>"`: in a project, runs the quick stage and stores the files when every output is correct, whatever the time. |
