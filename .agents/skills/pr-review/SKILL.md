---
name: pr-review
description: Code review with informed, blind and ownership-focused reviewers following REVIEW.md. Use when the user asks to review a diff or PR, wants a second opinion, requests a deeper review, or invokes the skill by name. Reports findings only; it never applies fixes.
---

# PR review

Review a diff with three reviewers:

- **The informed reviewer** gets the context — what the change is for, the commit
  messages, the PR description, the reasoning from this session. It reviews the way
  a colleague who sat in the design discussion would.
- **The blind reviewer** gets the diff and the repository and nothing else. No
  intent, no rationale, no commit prose. It cannot adopt the author's reasoning,
  because it has never seen it.
- **The ownership reviewer** is also blind to intent and focuses only on object
  lifecycle and boundary placement. It runs the ownership-boundary competition
  below so this analysis cannot disappear inside a broader correctness review.

The informed and blind reviewers run every pass described in `REVIEW.md`. The
interesting output is where they disagree: something the blind reviewer flags and
the informed one waved through is usually a place where knowing the intent made a
real problem look acceptable. The ownership reviewer supplements those passes
rather than replacing them.

This skill is only the mechanism. **Every rule about what to review for, what
counts as evidence, how to rank severity and what to skip lives in `REVIEW.md`.**
Pass those rules through unchanged. The ownership-boundary competition below is
an analysis procedure for applying those rules, not an additional reporting
category. Factual candidates still have to meet `REVIEW.md`'s evidence bar;
structural ownership findings use the exact evidence standard below.

## Instruction sources

Load review rules from these, in order:

- `REVIEW.md` at the repository root — the shared baseline.
- `~/.claude/REVIEW.md` — optional personal instructions. Include it if it
  exists, after the repo file. It is local to one machine, so anything that
  should apply to everyone belongs in the repo file instead.

Concatenate what you find and hand the combined text to all three reviewers,
labelling each section by the file it came from. Where a personal rule contradicts
the repo file, the personal rule wins for this local run — the person invoking the
review is its audience. Name the files you loaded in your final report, so it is
never ambiguous which rules were in force.

If none of these files exist, stop and say so rather than improvising review
criteria.

## Arguments

- **Target** (optional) — a ref range, branch, PR number, or path. Default: the
  uncommitted working diff; if the tree is clean, `git diff main...HEAD`.

## Procedure

1. Gather the review rules from the sources above.

2. Produce the diff with `git diff`, or `gh pr diff` for a PR number.

3. Launch all three reviewers **in parallel, as separate agents so each gets its
   own context window**. Give all three the combined review rules, the diff, and
   the reminder that they have full read access to the repository and are
   expected to open changed files in full and follow callers and callees. Then:
   - the **informed** reviewer additionally gets everything known about the intent
     of the change: commit messages, PR description, linked issues, and the
     relevant reasoning from this session;
   - the **blind** reviewer gets nothing beyond the diff. Withhold all of the
     above — see below.
   - the **ownership** reviewer gets the same context restrictions as the blind
     reviewer. Give it the ownership-boundary competition below and require an
     explicit comparison of every plausible candidate boundary. It reports only
     ownership findings and lifecycle traces, not general correctness findings.

4. Collect all three sets of findings. Merge duplicates that name the same root
   cause, keeping the better-evidenced write-up and recording when multiple
   reviewers reached it, which is a confidence signal. Keep findings only one
   reviewer raised — the divergence is the point, not noise to be reconciled
   away. Apply the skip rules from `REVIEW.md` to everything.

5. Report the surviving findings ranked most-severe first, using the severity
   markers from `REVIEW.md`. Tag each `informed`, `blind`, `ownership`, or the
   applicable combination, and call out explicitly anything the blind reviewer
   raised that the informed one did not. State plainly when nothing survived.

## Ownership-boundary competition

For each new behavior, trace the affected object through creation, semantic-role
assignment, configuration, consumption and finalization. Enumerate plausible
ownership boundaries along that path, especially functions that create or clone
the object, assign its role, or already configure adjacent invariants.

Compare those candidates explicitly. A downstream function does not own an
invariant merely because it can inspect the object's type or state. Prefer the
earliest boundary that has the concrete object, its semantic role and all
information required to enforce the invariant. Before accepting the current
placement, show why each earlier candidate is not the owner.

Run a counterfactual relocation test: determine whether moving the behavior to
each earlier candidate would remove behavior-specific parameters from generic
APIs, unrelated callers or generic execution paths without duplicating logic or
weakening validation. Report a structural finding only when a narrower existing
boundary clearly reduces that coupling; otherwise justify the current placement.

An ownership finding is a structural Nit. It does not need an invented runtime
failure scenario, but it must name the exact current location, the narrower
existing boundary and the concrete coupling or complexity removed by relocation.
The consolidating reviewer must not discard a finding that meets those three
requirements solely because it has no runtime failure scenario.

## What blind reviewers must not receive

Pass the diff and nothing that explains it: no summary of what the change is for,
no linked issue, no commit message prose, no design discussion from this session,
no account of why an approach was chosen. Produce its diff with `git diff` rather
than `git log -p`, since commit messages ride along invisibly in log output.

The blind and ownership reviewers do get the repository itself, and `AGENTS.md`
with it. That is intended: conventions are facts about the codebase rather than
justifications for this change, and the conventions pass in `REVIEW.md` depends
on them.

## Do not fix

Report only. Applying a fix is a separate role and a separate invocation — hand
the findings back and let the user decide. Do not stage, commit, or edit files as
part of this skill.

If the user has already run `/code-review` in this session, fold its findings
into the merge as an additional source and label them accordingly.
