# This model

- FLUX 3 Image Klein, the step-distilled model, with the FP8 weights. Text to image, 16 steps, no guidance.
- The text encoder pads a prompt to a multiple of 80 tokens. In the default workload, kinds 1 to 17 have 80 text
  tokens. Kinds 18, 19, 20 and 21 are 1024 x 1024 with 160, 240, 320 and 640 text tokens. Kinds 22 and 23 are
  832 x 1216 with 160 and 320. Kind 24 is 1344 x 768 with 320.
- Some kinds share a count of image tokens on different grids: kinds 2, 3 and 4 have 4032, kinds 5 and 6 have
  3952, and kinds 15 and 16 have 16384. A hidden prompt has the text length of its kind, with other words.
- The harness loads the model once with `flux3.pipeline.Pipeline(dits, text_encoder, autoencoder)`. Then it calls
  `Pipeline.generate("distilled", prompt, [], width, height, 16, None, seed)` for each image and takes the returned
  PIL image. Keep both of these as they are. Everything behind them is yours to change.
- Keep `Pipeline.start`, `Pipeline.step` and `Pipeline.decode` too, with the same arguments: the harness uses them
  to run single steps. `generate` must stay the chain of them: `decode` of the tokens after 16 calls of `step`,
  starting from `start`. `step` must keep calling `denoise_flow_map` with the two points of the schedule.
- The short warm-up call of the full stage is `Pipeline.generate` with 2 steps, on the practice prompt of the kind.
- A kind with `batch` asks for that many images of one prompt in one call, with the seeds that follow the seed of
  the case. The harness calls `Pipeline.generate_batch("distilled", prompt, width, height, 16, None, seeds)` when the
  code has it, and takes the returned list of PIL images, and else `generate` once for each seed. The starting code
  has none. Each image must be the one that `generate` makes with its seed. The warm-up of such a kind makes all its
  images with 2 steps.
- The prompt upsampler and the safety checks are not used.
- The images of this model are sensitive to rounding. In the harness's calibration, `torch.compile` on the
  transformer moved the images further than a step cache did, and so did one changed rounding step in the FP8
  quantization. The autoencoder in BF16 also moved them. Only a rerun, another memory layout of the autoencoder and
  the attention backend chosen by PyTorch moved them by 0.
- `.harness/bin/kb show models/flux-3-image-klein.md` has the numbers, under "Calibration". Compare them with the
  allowed difference in the rules above.
