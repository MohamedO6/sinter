# Sinter

[![tests](https://github.com/lucasliao0403/sinter/actions/workflows/tests.yml/badge.svg)](https://github.com/lucasliao0403/sinter/actions/workflows/tests.yml)

An inference optimization harness. A coding agent edits a model's inference code to make it faster. A change is kept only if its outputs on hidden cases match the original and it beats timing noise. Kept changes end up as commits on a branch. Sinter is built for fast iteration: the agent should learn whether an idea is correct and faster within seconds, and spend its time on ideas rather than on waiting.

## Needs

- A Linux machine with NVIDIA GPUs that you reach by SSH: your own, or one rented from any provider.
- A Claude Code login, and an HF token for gated weights. See [`.env.example`](.env.example).
- Or, in place of the machine, [Modal](https://modal.com) and an S3 bucket (`--modal`).

## Check the install

Runs on CPU, no accounts.

```
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
sinter originals --target fake --store store
sinter submit --target fake --store store --candidate targets/fake/code   # rejected: not faster
cp -r targets/fake/code fast && patch -s -d fast -p1 < targets/fake/calibration/fast.patch
sinter submit --target fake --store store --candidate fast                # kept
```

## Run a campaign on your GPU machine

```
ssh <machine>
curl -LsSf https://astral.sh/uv/install.sh | sh          # if the machine has no uv
git clone https://github.com/lucasliao0403/sinter && cd sinter && uv sync
curl -fsSL https://claude.ai/install.sh | bash && claude   # log in once, then quit
tmux                                                       # the campaign outlives the SSH session
sudo .venv/bin/sinter setup --target <name>                # the target's Python and weights, in /var/tmp/sinter
sudo .venv/bin/python -m targets.<name>.make_cases         # the hidden cases, once per store
sudo .venv/bin/sinter originals --target <name>
sudo .venv/bin/sinter campaign --target <name> --agent-dollars A --hours H --max-failures-in-a-row N
sudo .venv/bin/sinter status --campaign <id>
sudo .venv/bin/sinter stop --finish --campaign <id>       # end it early, with its final measurement
sudo .venv/bin/sinter export --campaign <id>              # kept commits on branch campaign/<id>
```

The campaign loop, the agent and every test run on the machine, and each test sees all its GPUs. Originals and limits belong to a GPU type, such as `B200`, whatever the number of GPUs; `CUDA_VISIBLE_DEVICES` narrows the GPUs that a run sees. With sudo, the code under test runs as an unprivileged user without the network, and the agent runs as your user with your Claude Code login. A command warns at its start when the machine allows less, as in a container. The store is `/var/tmp/sinter/store` unless `--store` or `HARNESS_STORE` names another, such as an S3 bucket. The GPUs cost nothing that sinter counts: `--hours` bounds the campaign.

A campaign is for one model, one GPU type and one workload: the kinds of request it serves and the share of each, a file in `targets/<name>/workloads/`. Add `--workload <workload>` to `originals` and `campaign` for one other than the default, whose kinds all count the same.

## Run a campaign on Modal

Add `--modal` to `weights`, `make_cases`, `originals` and `campaign`, and give a store on S3 and `--gpu-dollars G`. Each GPU run is a fresh Modal sandbox, paid by the second; paid commands show the price and ask first. `--host modal-cpu` also runs the loop and the agent in a Modal CPU sandbox. See [Where it runs](docs/modal-and-store.md).

## Your model

Add a folder under `targets/`. See [Add a target](docs/add-a-target.md) and the examples in `targets/`.

## Docs

[How it works](docs/how-it-works.md) · [Commands](docs/commands.md) · [Where it runs](docs/modal-and-store.md) · [An AWS GPU machine](docs/aws.md) · [Add a target](docs/add-a-target.md) · [Layout](docs/layout.md) · [Model licences](docs/model-licences.md) · [Security](docs/security.md) · [Glossary](docs/glossary.md) · [Features](FEATURES.md)
