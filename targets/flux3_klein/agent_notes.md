# This model

- FLUX 3 Image Klein, the step-distilled model, with the FP8 weights. Text to image, 16 steps, no guidance.
- The timed image size is 1024 x 1024. The second image size is 1344 x 768.
- The harness loads the model once with `flux3.pipeline.Pipeline(dits, text_encoder, autoencoder)`. Then it calls
  `Pipeline.generate("distilled", prompt, [], width, height, 16, None, seed)` for each image and takes the returned
  PIL image. Keep both of these as they are. Everything behind them is yours to change.
- The prompt upsampler and the safety checks are not used.
- The images of this model are sensitive to rounding. These differences from the original images were measured on a
  B200, as the average on the 0 to 255 scale:
  - 0: the autoencoder in another memory layout, and the attention backend chosen by PyTorch. Both leave the
    transformer's arithmetic as it is.
  - 18.8: `torch.compile` on the transformer. It makes the same picture with different fine detail.
  - 14.5: the FP8 quantization multiplies by 1/scale where the starting code divides by the scale.
  - 12.5 to 28.5: lossy changes, such as 15 steps or a step cache.
- Compare these numbers with the allowed difference in the rules above. A change to the transformer moves the image
  by 0 only if every operation gives the same bits: the same operations, in the same order, rounded at the same
  points.
