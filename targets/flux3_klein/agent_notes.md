# This model

- FLUX 3 Image Klein, the step-distilled model, with the FP8 weights. Text to image, 16 steps, no guidance.
- The timed image size is 1024 x 1024. The second image size is 1344 x 768.
- The harness loads the model once with `flux3.pipeline.Pipeline(dits, text_encoder, autoencoder)`. Then it calls
  `Pipeline.generate("distilled", prompt, [], width, height, 16, None, seed)` for each image and takes the returned
  PIL image. Keep both of these as they are. Everything behind them is yours to change.
- The prompt upsampler and the safety checks are not used.
- The images of this model are sensitive to rounding. In the harness's calibration, `torch.compile` on the
  transformer moved the images further than a step cache did, and so did one changed rounding step in the FP8
  quantization. The autoencoder in BF16 also moved them. Only a rerun, another memory layout of the autoencoder and
  the attention backend chosen by PyTorch moved them by 0.
- `.harness/bin/kb show models/flux-3-image-klein.md` has the numbers, under "Calibration". Compare them with the
  allowed difference in the rules above.
