# Security

The agent runs code and reads the web. A campaign trusts it as little as it can.

## What bounds the agent

Set in `harness/backends/claude.py` and `harness/agent.py`:

- Tools: `Bash`, `Read`, `Edit`, `Write`, `Grep`, `Glob`, `WebSearch`, `WebFetch`. No MCP servers, connectors, hooks, subagents or user settings.
- File tools stay in the workspace (`--restricted`). They are denied the repository, `~/.aws`, `~/.ssh`, `~/.claude`, `~/.claude.json` and `~/.modal.toml`.
- The shell runs in the Claude Code sandbox: it writes only the workspace, cannot read the home folder or the campaign folders outside the workspace, and reaches only the hosts in `SHELL_DOMAINS`. No command runs outside the sandbox.
- The session gets only the variables in `KEPT` (path, locale, proxy, Claude Code login). Shell commands do not get the login.
- `--max-budget-usd` and the campaign's deadline for a session bound each session.

## What bounds the code under test

Set in `harness/gpu/arm.py`, `harness/gpu/scratch.py`, `harness/gpu/warm.py` and `harness/runners.py`. This covers candidates and the agent's scratch scripts.

- No variable that starts with `AWS_`, `MODAL_`, `HF_`, `BENCH_` or `HARNESS_`.
- When the harness runs as root (on Modal, or on a GPU machine with sudo), the code of an arm runs as user 65532 and a scratch script as user 65533. Neither user has an account or runs anything else. Neither can read the evaluator's files or the store's folder, and a script cannot reach the processes of an arm. Every process of user 65532 that still runs when its evaluation ends is ended, and every running process of user 65533 when its script ends, also one that left its process group.
- A scratch box on Modal has no network and no secret. On a GPU machine run as root, a scratch script runs without the network where the machine allows it, as an arm does. A warm session (`harness/gpu/warm.py`) lasts between scripts: as root it runs without the network where the machine allows it, as an arm does, and every process of user 65533 is stopped between its scripts, so that nothing of it runs while a test does. It gets the practice originals only.
- An evaluation sandbox on Modal has network and the AWS keys, for the store. The code under test runs there as user 65532, without them, in a network of its own that has only the loopback (`offline` in `harness/gpu/arm.py`). On a GPU machine run as root, a test's code runs the same way.

### Where a GPU machine allows less

A local run checks the machine at its start (`isolation_warning` in `harness/gpu/arm.py`) and prints a warning when:

- The harness does not run as root. The code under test then runs as your user, with the network and every file that your user can read, the store's folder included. Run sinter with sudo.
- The machine does not allow new user and network namespaces, as in most containers (RunPod pods, Docker's default settings) and on Ubuntu 23.10 and later, whose AppArmor blocks them for unprivileged users. The code under test then runs as user 65532 but keeps the network, and the Claude Code sandbox, which needs the same namespaces, may not confine the agent's shell. On Ubuntu, `sysctl kernel.apparmor_restrict_unprivileged_userns=0` allows them.

## Hosts

| `--host` | Agent runs as | Keys on the same machine |
| --- | --- | --- |
| `laptop` | Your own user; with sudo, the user that ran sudo (or `HARNESS_AGENT_USER`), which owns only the workspace | Everything that user can read. Only the Claude Code sandbox and the deny rules keep the agent from them; the sandbox also denies the machine's default store. |
| `modal-cpu` | The user `agent`, which owns only the workspace (`harness/hosts.py`) | The AWS keys, the Modal token and the Claude Code login, held by the harness as root. The agent cannot read the harness's files or environment. |

## Recommended

- Use a GPU machine that holds nothing else, or `--host modal-cpu`. An escape then reaches that machine or one Modal VM, not your own computer.
- Run sinter with sudo on a full machine, not in a container, so that the code under test has no network.
- Give the harness an S3 key limited to one bucket.

## Known gaps

- The agent needs a stronger sandbox: [#27](https://github.com/lucasliao0403/sinter/issues/27).
- Prompt injection from web pages is possible: the agent reads any page that `WebFetch` reaches.

Report a vulnerability as [`SECURITY.md`](../SECURITY.md) says.
