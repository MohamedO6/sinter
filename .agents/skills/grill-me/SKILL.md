---
name: grill-me
description: Interview the user until the end goal of a task is crystal clear, then get it confirmed in writing before any work starts. Use when the user says "grill me", asks to be questioned or interviewed about a task, plan, or spec, or asks to make a goal clear. Also use before a large or costly task when you cannot say what "done" means.
---

# Grill me

Ask the user questions until the end goal of the task is crystal clear. Do no work on the task until the user confirms the goal in writing.

The end goal is the main subject. Design decisions come second, and only the high-level ones.

## What "crystal clear" means

The goal is clear when a different agent, who reads only the goal statement, can do both of these:

- Tell when the task is done.
- Tell which of two finished results the user prefers.

A clear goal has these parts:

- **Outcome**: what is true when the task is done. It is a state, not an activity. "The harness runs a second model with one new adapter file" is an outcome. "Make the harness general" is not.
- **Why**: what the outcome is for. The reason settles trade-offs that the outcome does not.
- **Done when**: what the user will look at to accept the result. Use a number, a command, or an example where one exists.
- **Out of scope**: what a reasonable person could expect, and that is not part of the task.
- **Constraints**: limits on money, time, and what must not change.
- **Priority**: which part gives way when two parts conflict.

## How to ask

1. Read first. Read the request, the repo, and any linked pages. Do not ask for a fact that you can find.
2. State the goal as you understand it now, in one or two sentences. If every part is already clear, go to "Confirm".
3. Ask one question per message. Start with the question whose answer changes the work the most.
4. Give your best guess with each question, so that the user can answer "yes". Use the question tool if you have one, with two to four options.
5. Finish all goal questions before any design question.

Keep each question short. Do not praise answers, and do not explain why you ask unless the user asks.

## Be strict

Do not accept an answer that leaves the goal open. Ask again, in a different way.

- A vague word ("faster", "better", "clean", "general", "works"): ask for the number, the example, or the check.
- An activity ("refactor X", "look into Y"): ask what is true afterwards.
- A solution ("use a queue"): ask what outcome the solution is for. The user can want the outcome and be wrong about the solution.
- An answer that conflicts with an earlier answer or with the repo: show the conflict and ask which one holds.
- "I don't know": offer two or three concrete goals, say what each one means for the work, and ask the user to pick.
- "You decide", for a part of the goal: do not decide. Propose one answer and ask for a yes. The goal belongs to the user.

There is no limit on the number of questions. But each question must remove a real doubt: do not ask a question when you can predict the answer.

If the user wants to stop early, say which parts are still unclear and what can go wrong because of each one. If the user still wants to stop, write those parts under "Assumptions".

## Design decisions

After the goal questions, list the design decisions that the goal leaves open and that are expensive to change later: for example the architecture, an interface that other work depends on, or a choice that spends money. Usually there are fewer than five.

For each one, recommend an option with a one-sentence reason. The user can accept it, change it, or leave it to you. Do not ask about low-level details. Those are yours to decide while you work.

## Confirm

Write the goal statement in this form:

    Goal: <the outcome, in one or two sentences>
    Why: <what it is for>
    Done when: <the checks the user will make>
    Out of scope: <what is not part of the task>
    Constraints: <limits>
    Priority: <what gives way in a conflict>
    Decisions: <each design decision, and who made it>
    Assumptions: <parts the user left open, or "none">

Ask the user to confirm it. A change from the user starts the questions again for that part. Start the task only after an explicit yes. Do not write the statement to a file unless the user asks.
