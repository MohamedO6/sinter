# Commands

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

Where a campaign runs (`--host`), where it keeps its folder and what it saves: [Modal, hosts and the store](modal-and-store.md).
