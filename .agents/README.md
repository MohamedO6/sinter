# Shared agent configuration

These files apply to all coding agents: Claude Code, Codex, and Cursor.

- `../AGENTS.md`: repository instructions.
- `skills/`: reusable tasks, one `<skill-name>/SKILL.md` for each skill.

Codex and Cursor read these paths directly. Claude Code reads them through two
links: `CLAUDE.md` imports `AGENTS.md`, and `.claude` is a symlink to `.agents`.
Edit the files in `.agents/`, not the links.

## Add a skill

Make the file `.agents/skills/<skill-name>/SKILL.md`:

```markdown
---
name: skill-name
description: What the skill does and when to use it.
---

Instructions for the task.
```

You do not need a new symlink. Use `/skill-name` in Claude Code or Cursor, or
`$skill-name` in Codex.
