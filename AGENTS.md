# Agent instructions

These instructions apply to Claude Code, Codex, and Cursor. Edit `AGENTS.md`;
`CLAUDE.md` imports it. Shared skills live in `.agents/skills/`, and `.claude` is
a symlink to `.agents`. Edit the files in `.agents/`, not the symlink. See
[`.agents/README.md`](.agents/README.md) for the layout and how to add a skill.

- Use the `gh` CLI for all GitHub operations: repos, issues, pull requests, releases, and the API.

## Commits and PRs

- Do not add `Co-Authored-By` lines to commit messages.
- Do not add a `🤖 Generated with Claude Code` footer, or any other attribution line, to PR bodies.
- Never rewrite an existing PR title or body without saying so first. The author may have edited the description by hand, and `gh pr edit --body-file` replaces it wholesale rather than merging. Propose the wording and let the author apply it, or get explicit agreement first. Telling them afterwards is too late, because the edit is already gone.
