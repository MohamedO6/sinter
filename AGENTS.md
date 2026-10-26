# Agent instructions

These instructions apply to Claude Code, Codex, and Cursor. Edit `AGENTS.md`;
`CLAUDE.md` imports it. Shared skills live in `.agents/skills/`, and `.claude` is
a symlink to `.agents`. Edit the files in `.agents/`, not the symlink. See
[`.agents/README.md`](.agents/README.md) for the layout and how to add a skill.

- Use the `gh` CLI for all GitHub operations: repos, issues, pull requests, releases, and the API.

## Writing

This applies to code, comments, docstrings, `README.md`, `AGENTS.md`, and skill files.

- Keep text concise and readable. Add only what a reader needs to use or change the current code.
- Describe the current state only. Never record history: no "previously A, now B", "changed from", "no longer", "renamed to", "new:", or "updated:" notes. Git keeps the history.
- When something changes, rewrite the affected text as if it was always that way. Delete text that no longer applies.
- Commit messages and PR descriptions are the exception: they describe the change.

## Benchmarks

The design is in the Benchmarks section of [`README.md`](README.md).

- Put run setups in `configs/`. Refer to other config files by name. Do not copy values between them.
- Do not edit a workload file that past runs used. Add a new workload file, so that old and new results stay comparable.
- Never commit run outputs (logs, metrics, raw results) to git. They go to S3.
- Change `vllm_args` with `bench run --set`, not with a new experiment file. Add `--tag` so the runs are easy to query.
- Run `bench run --dry-run` before a real run. A real run uses paid GPUs.
- Decide an A/B change with `bench run --paired` and `bench compare`. Timings from different hosts do not compare.
- Read the `serving-tuning-lessons` skill before you propose a config change.
- Run `bench search --dry-run` before a real search. A search uses paid GPUs, and the `llm` proposer uses API credits.
- To read results, use the DuckDB queries in `README.md`. Open `server.log` and `bench.log` only when a run fails.
- Run `uv run pytest` after a change to `bench/`.

## Issues and notes

- Open a GitHub issue with `gh issue create` for each bug you find and each future feature or change that you do not do now. Do not keep to-do lists in repo files.
- The user keeps notes and specs in Notion. Read or write Notion only when the user asks.
- Create new Notion pages under the [Inference Root Page](https://app.notion.com/p/405046be187980aebc14c708768b115e) in the "Inference" workspace, unless the user names another location.

## Commits and PRs

- Push after each commit, or after each small group of related commits. Do not leave commits only on the local branch.
- Make each commit one self-contained change that does one thing. This is usually one part of a feature, not the whole feature. If in doubt, make it smaller.
- About 100 changed lines is a good size. 1000 lines is usually too large. A change spread across many files is larger than its line count.
- Each commit leaves the repo working, with tests passing. Put related tests in the same commit as the code. If you add a function, add its first use in the same commit.
- Put refactors, such as moves and renames, in a separate commit from features and bug fixes. A small cleanup, such as a local rename, can go with the change.
- Put config and experiment files in a separate commit from the code that they use.
- Large commits are acceptable only to delete whole files or for changes from a trusted automatic tool, such as a formatter.
- Do not add `Co-Authored-By` lines to commit messages.
- Do not add a `🤖 Generated with Claude Code` footer, or any other attribution line, to PR bodies.
- Never rewrite an existing PR title or body without saying so first. The author may have edited the description by hand, and `gh pr edit --body-file` replaces it wholesale rather than merging. Propose the wording and let the author apply it, or get explicit agreement first. Telling them afterwards is too late, because the edit is already gone.
