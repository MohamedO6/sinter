# Contributing

```
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest --basetemp /tmp/sinter-tests    # a folder outside the repository
```

- Debug on the fake target first: `--target fake --local --store <folder>`. It is free and needs no account.
- Follow [`AGENTS.md`](AGENTS.md) for commits and writing.
- CI runs the tests on Python 3.11 and 3.13. They must pass.
- Report a vulnerability as [`SECURITY.md`](SECURITY.md) says, not in an issue.
