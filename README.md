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

A real target runs on rented Modal GPUs, B200s by default. `weights`, `originals`, `calibrate`, `profile`, `submit` and `campaign` start paid runs: each first says the GPU, its price per hour and, for a campaign, the caps, and asks to continue; `--yes` skips the question. A campaign stops at its caps, and then measures its final best once more on the GPU. `harness smoke` spends up to $8 of Claude budget.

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

## Modal and the store

- The harness reads its keys from `.env` on this machine, which git ignores. [`.env.example`](.env.example) lists them.
- On Modal the harness uses the app `inference-testing` and the volume `hf-cache`, which keeps the weights between runs; it makes both when they are missing, and uses a volume of that name that the account already has. `--host modal-cpu` also needs the secret `claude-code` (see above).
- The store is the folder or `s3://<bucket>/<prefix>` that `--store` or `HARNESS_STORE` names, or else `s3://$BENCH_S3_BUCKET/harness`. It holds the hidden cases, the original outputs, every attempt, every paid run and every campaign.

## Where things live

- Features of the harness, and the ones it removed: [`FEATURES.md`](FEATURES.md).
- Bugs and future features: GitHub issues.
- Run results: the store.

## More

- [How it works](docs/how-it-works.md): the keep rule, a test, sessions, profiles, scratch runs, projects, strategy sessions and single steps.
