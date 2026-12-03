# inference-testing

[![tests](https://github.com/lucasliao0403/inference-testing/actions/workflows/tests.yml/badge.svg)](https://github.com/lucasliao0403/inference-testing/actions/workflows/tests.yml)

A coding agent (headless Claude Code) makes a model's inference faster without changing its output. The harness keeps a change only when every output on hidden cases, which the agent never sees, matches the original model within limits calibrated for that model, and the gain is larger than the timing noise.

| Model | Speedup | GPU cost |
| --- | --- | --- |
| FLUX 3 Image Klein (FP8) | 4.41x, 1.94 s to 0.44 s per image | about $260 |
| Ming-Image-0.2-Design | 2.63x | about $32 |

Both are timed on one B200 at batch size 1, as the mean over the kinds of input: 24 for FLUX, 7 for Ming.

## Try it free

The `fake` target is a tiny model that runs on this machine's CPU. It needs Python 3.11 or later and no accounts or settings. From a fresh clone:

```
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
# make the original outputs of the starting code, in the folder store
harness originals --target fake --local --store store
# judge the starting code against itself: rejected, it is not faster
harness submit --target fake --local --store store --candidate targets/fake/code
# a patch that computes each row once instead of four times, with the same output
cp -r targets/fake/code fast && patch -s -d fast -p1 < targets/fake/calibration/fast.patch
# judge the patched code: kept, every output is the same and each kind is 75% faster
harness submit --target fake --local --store store --candidate fast
# set up a campaign and stop before the agent's first session
harness campaign --target fake --local --store store --gpu-dollars 1 --agent-dollars 1 --hours 1 --max-failures-in-a-row 1 --max-iterations 0
```

Without `--max-iterations 0` the agent works on the code. That needs a Claude Code login and spends up to `--agent-dollars` of Claude budget. Delete `store` and `fast` when you are done.

## Run on a real target

A real target needs a [Modal](https://modal.com) account for the GPUs, an S3 bucket and an AWS key for the store, a Claude Code login for the agent, and a Hugging Face token for gated weights. Copy [`.env.example`](.env.example) to `.env` and fill it in. Modal bills the GPU time, and each command that starts a paid run says the GPU and its price and asks first.

For FLUX 3 Image Klein on its B200:

```
harness weights --target flux3_klein     # put the weights on the Modal volume
harness originals --target flux3_klein   # make the original outputs
harness campaign --target flux3_klein --gpu-dollars G --agent-dollars A --hours H --max-failures-in-a-row N
harness status --campaign <id>           # follow it; report prints what happened
harness export --campaign <id>           # put the kept commits on the branch campaign/<id>
```

The four caps are required, and `campaign` prints the id. With `--host modal-cpu` the loop and the agent run in a Modal CPU sandbox and the command returns.

The store must hold the target's hidden cases; for a store that has none, run `python -m targets.<name>.make_cases` once. Each real target's `limits.json` holds the allowed difference on the B200. For another GPU, run `originals` and then `calibrate --write` with that `--gpu`.

The other targets are `ming_image_02_design`, `qwen` and `ergo`, and `fake_llm` for tests.

## Docs

- [How it works](docs/how-it-works.md): the keep rule, tests, sessions and projects.
- [Commands](docs/commands.md): every command and its options.
- [Modal, hosts and the store](docs/modal-and-store.md): where a campaign runs and what it saves.
- [Add a target](docs/add-a-target.md): the files of a target and its adapter.
- [Layout](docs/layout.md): the folders, and where features, issues and run results live.
- [`FEATURES.md`](FEATURES.md): the features of the harness, and the ones it removed.
