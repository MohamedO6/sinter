# Knowledge base

Pages that the optimization agent reads before it chooses a change. The Notion spec that [`README.md`](../README.md) links to describes the whole knowledge base.

- `hardware/`: one page per GPU.
- `models/`: one page per model, with what the harness measured on it.
- `kernels/`: the kernel tools of the GPU image: what each can do, with tested examples.
- `techniques.md`: optimizations that sources report on other models.

The folder holds what the agent cannot read on the web: facts about our copy of a target's code, and summaries that took many sources to build. The agent reads library documentation on the web, for the exact versions that a target pins.

## Rules

- Give the source of each fact. Each page gives the date its sources were read, and the GPU and software versions that its facts apply to.
- State what a source says or measured. Give no opinion and no advice.
- Write "not measured" or "not stated" where a source has no number. Do not estimate.
- Do not copy a value that its source changes over time, such as a price or the state of an open issue. Link to the source.
- The agent in a campaign cannot edit this folder. Lucas approves each change in a pull request.
