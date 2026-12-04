# Security

The agent runs code and reads the web. A campaign trusts it as little as it can.

## What bounds the agent

Set in `harness/backends/claude.py` and `harness/agent.py`:

- Tools: `Bash`, `Read`, `Edit`, `Write`, `Grep`, `Glob`, `WebSearch`, `WebFetch`. No MCP servers, connectors, hooks, subagents or user settings.
- File tools stay in the workspace (`--restricted`). They are denied the repository, `~/.aws`, `~/.ssh`, `~/.claude`, `~/.claude.json` and `~/.modal.toml`.
- The shell runs in the Claude Code sandbox: it writes only the workspace, cannot read the home folder or the campaign folders outside the workspace, and reaches only the hosts in `SHELL_DOMAINS`. No command runs outside the sandbox.
- The session gets only the variables in `KEPT` (path, locale, proxy, Claude Code login). Shell commands do not get the login.
- `--max-budget-usd` and the iteration's deadline bound each session.

## What bounds the code under test

Set in `harness/gpu/arm.py`, `harness/gpu/scratch.py` and `harness/runners.py`. This covers candidates and the agent's scratch scripts.

- No variable that starts with `AWS_`, `MODAL_`, `HF_`, `BENCH_` or `HARNESS_`.
- When the harness runs as root (on Modal), it runs as `nobody` and cannot read the evaluator's files.
- A scratch box on Modal has no network and no secret.
- An evaluation sandbox on Modal has network and the AWS keys, for the store. The code under test runs there as `nobody`, without them, in a network of its own that has only the loopback (`offline` in `harness/gpu/arm.py`).

## Hosts

| `--host` | Agent runs as | Keys on the same machine |
| --- | --- | --- |
| `laptop` | Your own user | Everything your user can read. Only the Claude Code sandbox and the deny rules keep the agent from them. |
| `modal-cpu` | The user `agent`, which owns only the workspace (`harness/hosts.py`) | The AWS keys, the Modal token and the Claude Code login, held by the harness as root. The agent cannot read the harness's files or environment. |

## Recommended

- Use `--host modal-cpu`. An escape then reaches one Modal VM, not your machine.
- Give the harness an S3 key limited to one bucket.

## Known gaps

- The agent needs a stronger sandbox: [#27](https://github.com/lucasliao0403/sinter/issues/27).
- Prompt injection from web pages is possible: the agent reads any page that `WebFetch` reaches.

Report a vulnerability as [`SECURITY.md`](../SECURITY.md) says.
