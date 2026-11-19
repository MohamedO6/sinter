# This model

- FLUX 3 Image Klein, the step-distilled model, with the FP8 weights. Text to image, 16 steps, no guidance.
- The timed image size is 1024 x 1024. The second image size is 1344 x 768.
- The harness loads the model once with `flux3.pipeline.Pipeline(dits, text_encoder, autoencoder)`. Then it calls
  `Pipeline.generate("distilled", prompt, [], width, height, 16, None, seed)` for each image and takes the returned
  PIL image. Keep both of these as they are. Everything behind them is yours to change.
- The prompt upsampler and the safety checks are not used.
- Packages: torch 2.11.0 (CUDA 13.0), torchvision 0.26.0, triton 3.6.0, transformers 5.8.1, safetensors, numpy,
  pillow.
