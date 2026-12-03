# inference-testing

[![tests](https://github.com/lucasliao0403/inference-testing/actions/workflows/tests.yml/badge.svg)](https://github.com/lucasliao0403/inference-testing/actions/workflows/tests.yml)

A coding agent (headless Claude Code) edits a model's inference code to make it faster without changing its output. At the end you get the kept changes as commits on a git branch, and each one passed the harness's judge.

## Your model

A model is a target: a folder `targets/<name>/` with the starting code, an adapter that loads it and makes the output of one case, practice and hidden cases, and calibration patches that set how far an output may move. [Add a target](docs/add-a-target.md) lists the files. Image models and language models work today. The output of a case can be any numpy array, and the adapter says how to measure the difference between two outputs.

The targets in `targets/` serve as examples. `flux3_klein` and `ming_image_02_design` are image models, `qwen` and `ergo` are language models, and `fake` and `fake_llm` are tiny models that run on a CPU.

## The judge

A change is kept only when every output on hidden cases, which the agent never sees, is within limits calibrated for that model and GPU, and the time per output falls by more than the timing noise of paired runs against the current best. [How it works](docs/how-it-works.md) gives the full rule.

## What you need and what it costs

A [Modal](https://modal.com) account for the GPUs, an S3 bucket and an AWS key for the store, a Claude Code login for the agent, and a Hugging Face token for gated weights. Copy [`.env.example`](.env.example) to `.env` and fill it in.

Every campaign needs four caps: GPU dollars, agent dollars, hours, and failures in a row. Each command that starts a paid GPU run first prints the GPU and its price per hour, and the caps for a campaign, and asks before it starts.

## Check the install

The `fake` target runs on this machine's CPU with Python 3.11 or later, and needs no accounts:

```
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
# make the original outputs of the starting code, in the folder store
harness originals --target fake --local --store store
# judge the starting code against itself: rejected, it is not faster
harness submit --target fake --local --store store --candidate targets/fake/code
# a patch that does less work for the same output
cp -r targets/fake/code fast && patch -s -d fast -p1 < targets/fake/calibration/fast.patch
# judge the patched code: kept
harness submit --target fake --local --store store --candidate fast
# set up a campaign and stop before the agent's first session
harness campaign --target fake --local --store store --gpu-dollars 1 --agent-dollars 1 --hours 1 --max-failures-in-a-row 1 --max-iterations 0
```

## Run a campaign

```
harness weights --target <name>     # put the weights on the Modal volume
harness originals --target <name>   # make the original outputs
harness campaign --target <name> --gpu-dollars G --agent-dollars A --hours H --max-failures-in-a-row N
harness status --campaign <id>      # follow it
harness export --campaign <id>      # put the kept commits on the branch campaign/<id>
```

`campaign` prints the id. A target also needs its hidden cases in the store and its limits on your GPU type ([Make it ready](docs/add-a-target.md#make-it-ready)). [Commands](docs/commands.md) lists every command and option.

## Safety

The agent runs code and reads the web, so its shell runs in a sandbox that reads and writes only its workspace, a copy of the target's code, and reaches only listed hosts; the code under test runs without the harness's keys ([the agent's workspace](docs/modal-and-store.md#the-agents-workspace)).

## Docs

[How it works](docs/how-it-works.md), [Commands](docs/commands.md), [Modal, hosts and the store](docs/modal-and-store.md), [Add a target](docs/add-a-target.md), [Layout](docs/layout.md) and [`FEATURES.md`](FEATURES.md), the features of the harness and the ones it removed.
