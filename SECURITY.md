# Security policy

Report a vulnerability in a private [security advisory](https://github.com/lucasliao0403/sinter/security/advisories/new). Do not open a public issue.

In scope:

- A way for the agent or the code under test to escape its bounds, read a key, or see a hidden case.
- A way to make the harness keep a change whose outputs differ from the originals.

Out of scope: the models, their weights and their upstream code.

What bounds the agent and the known gaps: [docs/security.md](docs/security.md).
