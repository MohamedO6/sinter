# Knowledge base

Pages that the optimization agent reads before it chooses a change. The Notion spec that [`README.md`](../README.md) links to describes the whole knowledge base.

- `hardware/`: one page per GPU.
- `models/`: one page per model.
- `software/`: one page per part of the software stack.
- `techniques.md`: optimizations that keep the output the same.

## Rules

- Give the source of each fact. Each page gives the date its sources were read, and the GPU and software versions that its facts apply to.
- State what a source says or measured. Give no opinion and no advice.
- Write "not measured" or "not stated" where a source has no number. Do not estimate.
- The agent in a campaign cannot edit this folder. Lucas approves each change in a pull request.
