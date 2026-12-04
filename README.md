# Sinter

[![tests](https://github.com/lucasliao0403/sinter/actions/workflows/tests.yml/badge.svg)](https://github.com/lucasliao0403/sinter/actions/workflows/tests.yml)

An inference optimization harness. A coding agent edits a model's inference code to make it faster. A change is kept only if its outputs on hidden cases match the original and it beats timing noise. Kept changes end up as commits on a branch.

## Needs

- Python 3.11+
- [Modal](https://modal.com) (GPUs), an S3 bucket, a Claude Code login, an HF token for gated weights. See [`.env.example`](.env.example).

## Check the install

Runs on CPU, no accounts.

```
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
sinter originals --target fake --local --store store
sinter submit --target fake --local --store store --candidate targets/fake/code   # rejected: not faster
cp -r targets/fake/code fast && patch -s -d fast -p1 < targets/fake/calibration/fast.patch
sinter submit --target fake --local --store store --candidate fast                # kept
```

## Run a campaign

```
sinter weights --target <name>
sinter originals --target <name>
sinter campaign --target <name> --gpu-dollars G --agent-dollars A --hours H --max-failures-in-a-row N
sinter status --campaign <id>
sinter stop --finish --campaign <id>   # end it early, with its final measurement
sinter export --campaign <id>      # kept commits on branch campaign/<id>
```

A campaign is for one model, one GPU type and one workload: the kinds of request it serves and the share of each, a file in `targets/<name>/workloads/`. Add `--workload <workload>` to `originals` and `campaign` for one other than the default, whose kinds all count the same. Paid commands show the price and ask first.

## Your model

Add a folder under `targets/`. See [Add a target](docs/add-a-target.md) and the examples in `targets/`.

## Docs

[How it works](docs/how-it-works.md) · [Commands](docs/commands.md) · [Modal and the store](docs/modal-and-store.md) · [Add a target](docs/add-a-target.md) · [Layout](docs/layout.md) · [Model licences](docs/model-licences.md) · [Security](docs/security.md) · [Glossary](docs/glossary.md) · [Features](FEATURES.md)
