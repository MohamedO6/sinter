# This model

- A tiny stand-in for an image model, in `fakemodel.py`. It runs on a CPU.
- The harness calls `fakemodel.Pipeline().generate(prompt, seed, width, height)` and takes the returned array.
  Keep that as it is.
- Keep `Pipeline.start(prompt, seed, width, height)`, `Pipeline.step(x, index)` and `Pipeline.decode(x)` too: the
  harness uses them to run single steps. `generate` must stay the chain of them.
