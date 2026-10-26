# Review instructions

These instructions govern code review of this repository. Keep the rules written
out here rather than pointing at other files. The exception is the repository's
own conventions in `AGENTS.md`, which reviewers load themselves.

## What to do

Four passes over the same diff. For all four, read past the changed hunks: open
each changed file in full and read the callers and callees of what it touches. Most
real bugs are a claim about two files at once, so a finding visible from inside the
diff alone is usually the shallow kind.

1. **The normal review.** Correctness bugs — logic errors, bad edge cases,
   concurrency and lifetime mistakes, error-handling gaps — plus reuse,
   simplification and efficiency cleanups: duplicated logic an existing helper
   already covers, needless indirection, dead fields and branches, avoidable
   copies and allocations.
2. **An adversarial pass.** Assume the diff is wrong and set out to prove it,
   rather than checking whether it looks fine. Compiling, passing lint, matching
   the surrounding style and plausible naming are not evidence of correctness. How
   you attack it is your judgement — choose the approach that fits the change.
3. **A conventions pass.** Check the change against the conventions in
   `AGENTS.md`. Flag conventions the change newly breaks; do not flag
   pre-existing style in code the diff merely touches.
4. **An ownership and lifecycle pass.** For each new behavior, identify where the
   affected object is created, configured and finalized. Ask whether the change is
   implemented at the narrowest boundary that owns the invariant, or threaded
   through a broader, unrelated execution path. Trace early returns and alternate
   paths before recommending movement.

For every new behavior, provide a lifecycle trace in the review output naming its
creation, configuration, consumption and finalization sites with `file:line`.
Name the narrowest existing boundary that owns the invariant and justify the
current placement. A "no findings" result without these traces is incomplete.

## Evidence bar

Report a finding when you can state both:

- the `file:line` in the source that produces the behavior — not an inference
  from a name, a comment, or a type signature; and
- a concrete failure scenario: specific inputs or state, leading to a specific
  wrong result, panic, hang, leak, or corrupted state.

Structural findings are the exception. Report them as Nits only when you can
identify the exact location, a narrower existing ownership boundary and the
concrete complexity caused by the current placement. Do not invent a failure
scenario.

If you cannot produce both, say what you suspect and why you could not confirm
it, rather than reporting it as a defect. Do not manufacture findings — "no
factual issues" is a correct and expected outcome.

## Severity

- 🔴 **Important** — would break behavior, corrupt or leak data, hang, crash, or
  block a rollback. Contract breaks between components are Important — API
  schema changes, config format changes, or wire-format changes applied on only
  one side — because they fail in production rather than in CI.
- 🟡 **Nit** — worth fixing but not blocking: naming, structure, redundancy, and
  the convention violations from the conventions pass.
- 🟣 **Pre-existing** — a real bug in code this diff did not introduce. Report it,
  but keep it clearly separated from what the change is responsible for.

## Do not report

- Anything a linter or formatter already enforces: formatting, import order,
  lint rules, spelling.
- Generated files, vendored or third-party code, and lockfiles.
- Missing test coverage as a finding of its own. Mention it in a summary line if
  a change genuinely needs a test, but do not open a per-file finding for it.
