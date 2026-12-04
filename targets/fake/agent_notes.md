# This model

- A tiny stand-in for an image model, in `fakemodel.py`. It runs on a CPU.
- The harness calls `fakemodel.Pipeline().generate(prompt, seed, width, height)` and takes the returned array.
  Keep that as it is.
- Keep `Pipeline.start(prompt, seed, width, height)`, `Pipeline.step(x, index)` and `Pipeline.decode(x)` too: the
  harness uses them to run single steps. `generate` must stay the chain of them.
- A kind with `batch` asks for that many images of one prompt in one call, with the seeds that follow the seed of
  the case. The harness calls `Pipeline().generate_batch(prompt, seeds, width, height)` when the code has it, and
  takes the returned list of arrays, and else `generate` once for each seed. Each image must be the one that
  `generate` makes with its seed.
