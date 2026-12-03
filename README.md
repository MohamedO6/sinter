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

## Commands

Each command takes `--target`. `--local --store <folder>` runs a fake target on this machine, and `--gpu` picks another Modal GPU type. [Commands](docs/commands.md) has every option.

| Command | What it does |
| --- | --- |
| `harness weights` | Puts the weights on the Modal volume. |
| `harness originals` | Makes the original outputs, once for each GPU type. |
| `harness calibrate` | Runs the calibration candidates; `--write` saves the allowed difference to `limits.json`. |
| `harness submit --candidate <folder>` | Evaluates one folder of code and prints the verdict. |
| `harness profile` | Profiles one output of each kind and prints the time of each stage. |
| `harness campaign` | Starts a campaign; `--resume <id>` continues one from the store. |
| `harness status --campaign <id>` | Prints the state, the attempts and the cost of a campaign. |
| `harness report --campaign <id>` | Prints what happened in a campaign. |
| `harness smoke --host <host>` | Runs one iteration on the fake target with the real agent, and prints PASS or FAIL. |
| `harness stop --campaign <id>` | Ends the sandbox of a campaign. |
| `harness export --campaign <id>` | Puts the kept commits on a branch `campaign/<id>` for review. |

## Run a campaign on a real target

For FLUX 3 Image Klein (`flux3_klein`) on its B200:

1. Fill in `.env` (see [Settings](#settings)) and log in to Claude Code.
2. The store must hold the target's hidden cases, at `targets/<name>/kinds/hidden.json`. For a store that has none, `python -m targets.<name>.make_cases` draws them once and rewrites `targets/<name>/cases/practice.json` to match.
3. `harness weights --target flux3_klein`, then `harness originals --target flux3_klein`.
4. `limits.json` of each real target holds the allowed difference on the B200. For another GPU type, run `originals` and then `calibrate --write` with that `--gpu`.
5. `harness campaign --target flux3_klein --gpu-dollars G --agent-dollars A --hours H --max-failures-in-a-row N`. The four caps are required. It prints the id of the campaign. With `--host modal-cpu` the loop and the agent run in a Modal CPU sandbox and the command returns; that needs the Modal secret `claude-code` ([Modal, hosts and the store](docs/modal-and-store.md)).
6. Follow it with `harness status` and `harness report`, and when it ends put its kept commits on a branch with `harness export`.

## Settings

[`.env.example`](.env.example) lists every setting that the harness reads. Copy it to `.env` and fill in what you need. The free path needs none.

## More

- [How it works](docs/how-it-works.md): the keep rule, a test, sessions, profiles, scratch runs, projects, strategy sessions and single steps.
- [Commands](docs/commands.md): every command and its options.
- [Modal, hosts and the store](docs/modal-and-store.md): where a campaign runs, what it saves, the agent's workspace, and what Modal and the store hold.
- [Add a target](docs/add-a-target.md): the files of a target and what its adapter provides.
- [Layout](docs/layout.md): the folders of the repository, and where features, issues and run results live.
- [`FEATURES.md`](FEATURES.md): every feature of the harness, and the ones it removed.
