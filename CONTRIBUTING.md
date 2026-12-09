# Contributing

```
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest
```

- The temporary folders of the tests are in one folder for each worktree, with a folder of its own for each
  session, so sessions can run side by side. A given `--basetemp` is emptied when a session starts.
- Debug on the fake target first: `--target fake --store <folder>`. It is free and needs no account.
- Follow [`AGENTS.md`](AGENTS.md) for commits and writing.
- CI runs the tests on Python 3.11 and 3.13. They must pass.
- Report a vulnerability as [`SECURITY.md`](SECURITY.md) says, not in an issue.
