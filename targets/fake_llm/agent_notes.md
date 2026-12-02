# This model

- A tiny stand-in for a language model, in `fakellm.py`. It runs on a CPU.
- The harness calls `fakellm.Model().generate(prompt, seed, batch, prompt_tokens, new_tokens)` and takes the returned
  scores. Keep that as it is.
- Keep `Model.start(prompt, seed, batch, prompt_tokens, new_tokens)`, `Model.layer(x, index)` and
  `Model.scores(x, prompt_tokens)` too: the harness uses them to run single steps, one layer each. `generate` must
  stay the chain of them.
