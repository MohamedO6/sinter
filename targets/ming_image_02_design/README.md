# Ming-Image-0.2-Design

- `code/`: the starting code. It is a copy of https://github.com/inclusionAI/Ming-Image at commit `d5615110e3ae7d27f270eafe5556d669b2069971` (2026-11-26), without the `assets/`, `examples/` and `tests/` folders. Its license is `code/LICENSE` (MIT). The harness added the single steps (`start`, `step` and `decode` of `diffusion/pipeline.py`, passed through `generator.py`, `modeling_bailingmm2.py` and `infer.py`) and `text_to_image.py`, which loads the model as `infer.py` does with its default options. A campaign edits a copy of this folder, and this folder makes the original images, so do not edit it.
- `adapter.py`: how the harness loads the model and makes one image.
- `runtime.json`: the GPU, the Python packages and the weight files of a run. The weights are pinned to the Hub commit `3538f4c` of 2026-11-26.
- `cases/practice.json`: one practice case for each kind of input. The hidden cases are only in the store, at `targets/ming_image_02_design/kinds/hidden.json`.
- `make_cases.py`: writes both sets of cases.
- `agent_notes.md`: what the briefing tells the agent about this model.
- `calibration/`: the candidates of `harness calibrate`.
- `limits.json`: the allowed difference on the B200, with step limits, from the calibration run `20261201-070000-full`.

The weights have the MIT license. The Hub repository is not gated.

`knowledge/models/ming-image-0.2-design.md` has the facts about the model, their sources, and what the harness measured.

## Packages

The maker pins torch 2.4.0, which has no kernels for the B200. The image has the torch 2.11, Triton and kernel tools of the FLUX 3 Image Klein image, and the maker's pins of every other package. `transformer-engine` is left out: the code imports it only for an RMSNorm of the vision tower, which text to image does not run, and works without it.

## The GPU

One arm of the starting code peaked at 50.1 to 50.6 GiB on the kinds at the 1024 level and at 61.0 to 63.9 GiB on the kinds at the 2048 level, weights included. The maker validates the model on one GPU with 80 GiB. An evaluation loads two arms on one GPU, so a test needs room for two: about 128 GiB, which the B200 has and the H200 (141 GB) does not leave room for. An H100 or an H200 can make originals and profiles and run scratch scripts that load one arm. The L40S (48 GB) cannot hold the weights.

## Kinds of input

A kind is one image size with one text length. Each kind has one practice case and one hidden case, and each kind counts the same in a verdict.

Five things change with the input, and the kinds cover each:

- **Image tokens.** The code makes an image at the nearest size of a fixed list, at the 1024 or the 2048 level, and the transformer has (width ÷ 16) × (height ÷ 16) image tokens, padded to a multiple of 32.
- **Caption tokens.** The caption of the transformer is 256 query tokens from the connector and one token for each token of the prompt in the chat template, padded to a multiple of 32. The language model runs on the prompt and the 258 query tokens, so its work grows with the prompt too.
- **Grid.** Two sizes with the same token count on different grids take other kernels and other position codes.
- **A size between the levels.** The code makes the image at a size of the list and scales it to the size asked for.
- **The alpha channel.** Every image has four channels, and a prompt can ask for a transparent background.

| Kind | Size | Image tokens | Caption tokens | Why |
| --- | --- | --- | --- | --- |
| 1 | 2048×2048 | 16384 | 512 | The default size of the code and the model card, with a prompt as long as the card's example. |
| 2 | 1024×1024 | 4096 | 512 | The size the card names for faster square images. |
| 3 | 2560×1440 | 14400 | 512 | The 16:9 example of the card: web pages and slides. |
| 4 | 1440×2560 | 14400 | 512 | Kind 3 turned to 9:16, a phone screen: the same token count on another grid. |
| 5 | 2432×1824 | 17328 | 512 | The 4:3 example of the card. Its image tokens are not a multiple of 32, so the transformer pads them. |
| 6 | 1664×2496 | 16224 | 512 | The 2:3 example of the card: posters. |
| 7 | 1280×720 | 3600 | 512 | 16:9 at the 1024 level, for slides. Its image tokens are padded to a multiple of 32. |
| 8 | 1920×1080 | 3600 | 512 | Full HD, a size between the levels: the code makes 1280×720 and scales the image up to the size asked for. |
| 9 | 1152×3456 | 15552 | 512 | A tall 1:3 infographic, the narrowest grid in the set: 72 × 216. |
| 10 | 2048×2048 | 16384 | 320 | A short prompt for a transparent asset, with one of the maker's fixed phrases for an alpha channel. |
| 11 | 2048×2048 | 16384 | 1664 | A structured JSON prompt, the form the maker recommends, as long as the maker's example. |
| 12 | 1024×1024 | 4096 | 1664 | The JSON prompt of kind 11 at 1024×1024, where the caption is a large share of the tokens. |

`python -m targets.ming_image_02_design.make_cases` draws the cases and fits each prompt to its caption length with the model's own processor, in a Modal CPU sandbox. `python -m targets.ming_image_02_design.make_cases table` prints this table.

The prompts are design requests, as the maker shows the model in use: landing pages, phone screens, posters, slides, infographics and product visuals with short quoted text, transparent assets that start with one of the maker's fixed phrases for an alpha channel, and structured JSON prompts in the form of the maker's prompt rewriter.

Not in the set:

- Sizes from 4:1 to 1:4 other than 1:3. They take the same arithmetic as the kinds on other grids.
- Image editing and layer decomposition. They are other tasks of the same code, and the layer model has other weights.
- Guidance above 1. The maker's default for text to image is 1.0, which runs one pass of the transformer per step.

### Where the sizes come from

No public sample of requests to this model was found. The sizes are the ones that the model card and the code name: 2048×2048 as the default, 2560×1440, 2432×1824 and 1664×2496 as the 2K examples, and 1024×1024 for faster square images. The other kinds are the uses that the maker shows (web pages, phone UIs, posters, slides, infographics and transparent assets) at the nearest sizes of the code's list, and one common size between the levels.
