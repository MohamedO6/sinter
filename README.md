# inference-testing

Goal: a loop that lets a coding agent make an open-weight model run faster without changing what the model outputs. The first model is FLUX 3 Image Klein (FP8).

The spec is in Notion: [Spec: General-purpose inference optimization harness](https://app.notion.com/p/41d046be18798173b5d5eb69fe15106e).

## How it works

A campaign is a loop. A coding agent (headless Claude Code) changes the inference code of a model. The harness runs the change and the current best on the same GPU, compares the images to the original images, and keeps the change only if the images match and it is faster. The spec has the design.

## Layout

- `harness/`: the harness. Nothing in it is specific to one model.
  - `harness/gpu/`: the part that runs on the GPU box. It has no Modal code.
- `targets/<name>/`: one model. `code/` is the starting code, `adapter.py` loads it, `runtime.json` names the GPU and the packages, `cases/practice.json` holds the practice prompts, `calibration/` holds the candidates that set the allowed difference, and `limits.json` holds that difference for each GPU type.
  - `targets/flux3_klein/`: FLUX 3 Image Klein.
  - `targets/fake/`: a tiny model that runs on a CPU, for tests of the harness.
- `tests/`: run them with `.venv/bin/python -m pytest`.

## Commands

Install with `python -m venv .venv && .venv/bin/pip install -e ".[dev]"`. Each command takes `--target`. Add `--local --store <folder>` to run the fake target on this machine. `--gpu` picks another Modal GPU type.

| Command | What it does |
| --- | --- |
| `harness weights` | Puts the weights on the Modal volume. |
| `harness originals` | Makes the original images, once for each GPU type. |
| `harness calibrate` | Runs the calibration candidates. `--write` saves the allowed difference to `limits.json`. |
| `harness submit --candidate <folder>` | Evaluates one folder of code by hand and prints the verdict. |
| `harness campaign --gpu-dollars G --agent-dollars A --hours H --max-failures-in-a-row N` | Starts a campaign. The four caps are required. `--message "..."` adds your own instructions to every briefing. `--folder` continues one. |
| `harness export --folder <campaign folder>` | Puts the kept commits on a branch `campaign/<id>` for review. |

A campaign folder is in `/Users/Shared/inference-campaigns/`. The agent works in its `workspace/` folder, in a sandbox that reads and writes only that folder. The agent reads the web with its search and fetch tools, and its shell reaches only the hosts in `SHELL_DOMAINS` in `harness/agent.py`.

## Compute

- Modal ($500 in credits): use for runs on one GPU. Runs on 8 GPUs use all the credits in a short time.
- AWS (large pool of credits): use for all work with 8 GPUs.

## Infrastructure

- Modal app `inference-testing`.
  - Volume `hf-cache`: keeps the weights between runs.
  - A run gets its keys from `.env` on this machine. The Modal secrets `inference-testing-hf` and `inference-testing-aws` exist, and the harness does not use them.
- S3 bucket for run outputs, under the prefix `harness/`. `BENCH_S3_BUCKET` names it. It holds the hidden prompts, the original images, every attempt and every paid run.
- Local keys are in `.env`, which git ignores.

## Where things live

- Bugs and future features: GitHub issues.
- Run results: S3.
- Notes and specs: Notion.
