# This model

- Ming-Image-0.2-Design, text to image, with the maker's defaults: 12 steps, guidance 1.0 (one pass of the
  transformer per step), BF16. It makes RGBA images, and the alpha channel is compared like the colors.
- A language model (a mixture of experts) reads the prompt and 256 query tokens. A 28-layer connector turns the
  query tokens into 256 caption tokens, and three layers of the language model give one more caption token for
  each token of the prompt. The 6B transformer runs on the image tokens and the caption tokens, each padded to a
  multiple of 32. The autoencoder decodes four channels.
- The code makes each image at the nearest size of a fixed list, at the 1024 or the 2048 level, and scales it to
  the size asked for when they differ. Kind 8 (1920 x 1080) is made at 1280 x 720.
- The kinds of the default workload are 1, 2, 3, 7, 8, 10 and 12. Kinds 1, 2, 3, 7 and 8 have a caption of 512
  tokens, kind 10 of 320, and kind 12 of 1664 (a structured JSON prompt). A hidden prompt has the caption length of its kind, with other
  words.
- The harness loads the model once with `text_to_image.TextToImage(model_directory)`. Then it calls
  `TextToImage.generate(prompt, width, height, seed)` for each image and takes the returned PIL image. Keep both of
  these as they are. Everything behind them is yours to change.
- Keep `TextToImage.steps`, `TextToImage.start`, `TextToImage.step` and `TextToImage.decode` too, with the same
  arguments: the harness uses them to run single steps. `generate` must stay the chain of them: `decode` of the
  state after 12 calls of `step`, starting from `start`.
- The short warm-up call of the full stage is `TextToImage.generate` with `steps=2`, on the practice prompt of the
  kind.
- A kind with `batch` asks for that many images of one prompt in one call, with the seeds that follow the seed of
  the case. The harness calls `TextToImage.generate_batch(prompt, width, height, seeds)` when the code has it, and
  takes the returned list of PIL images, and else `generate` once for each seed. The starting code has none. Each
  image must be the one that `generate` makes with its seed. The warm-up of such a kind passes `steps=2`.
- The maker's prompt rewriter, image editing and layer decomposition are not used.
