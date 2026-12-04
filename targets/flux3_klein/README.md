# FLUX 3 Image Klein

- `code/`: the starting code. It is modified from https://github.com/black-forest-labs/flux-3-image-klein at commit `bfc8889a4497f846416f253a3972a1941ac698b9`, without the `assets/` and `examples/` folders. Its license is `code/LICENSE` (Apache 2.0). A campaign edits a copy of this folder, and this folder makes the original images, so do not edit it.
- `adapter.py`: how the harness loads the model and makes one image.
- `runtime.json`: the GPU, the Python packages and the weight files of a run.
- `cases/practice.json`: one practice case for each kind of input. The hidden cases are only in the store, at `targets/flux3_klein/kinds/hidden.json`.
- `make_cases.py`: writes both sets of cases.

The weights have the FLUX Kommunity License v1.0.

## Kinds of input

A kind is one image size with one text length. Each kind has one practice case and one hidden case, and each kind counts the same in a verdict. The set has no weights for how often people ask for a size.

Four things change with the input, and the kinds cover each:

- **Token counts.** An image has (width ÷ 16) × (height ÷ 16) tokens. The text encoder pads a prompt to a multiple of 80 tokens. The transformer runs on the image tokens, the text tokens and both together.
- **Rows padded to 128.** The FP8 layers pad the row count to a multiple of 128. A count that is already a multiple takes another path.
- **Shared token counts.** Code that keeps one CUDA graph for each pair of token counts uses the same graph for two sizes with the same count.
- **Pixel count.** It changes which GPU kernels are picked, the memory, and the sums in the group norm of the autoencoder.

| Kind | Size | Image tokens | Text tokens | Why |
| --- | --- | --- | --- | --- |
| 1 | 1024×1024 | 4096 | 80 | The square default. 4096 image tokens, a multiple of 128. |
| 2 | 1344×768 | 4032 | 80 | The most common 16:9 size. 4032 image tokens. |
| 3 | 768×1344 | 4032 | 80 | Kind 2 rotated: the same token count on another grid. 2% of posts. |
| 4 | 896×1152 | 4032 | 80 | A third grid, 56 x 72, with 4032 image tokens. 3% of posts. |
| 5 | 832×1216 | 3952 | 80 | The most posted size, 17% of posts. |
| 6 | 1216×832 | 3952 | 80 | Kind 5 rotated. 4% of posts. |
| 7 | 832×1248 | 4056 | 80 | The top size of the FLUX family, 11% of its posts, and the example size in the model's README. |
| 8 | 1024×1536 | 6144 | 80 | The third most posted size, 8%. 1.6 megapixels and 6144 image tokens, a multiple of 128. |
| 9 | 928×1152 | 4176 | 80 | 3% of the posts of the FLUX family. |
| 10 | 768×1376 | 4128 | 80 | 3% of the posts of the FLUX family. |
| 11 | 896×1184 | 4144 | 80 | Image and text together are 4224 tokens, exactly 33 x 128, so the FP8 layers pad nothing. |
| 12 | 256×256 | 256 | 80 | The smallest plausible size. Fixed costs are the largest share here. |
| 13 | 512×512 | 1024 | 80 | A common preview size. |
| 14 | 1920×1088 | 8160 | 80 | About 2 megapixels. The 16:9 example in the API documentation of Black Forest Labs. |
| 15 | 2048×2048 | 16384 | 80 | The stated maximum, 4 megapixels. Four times the memory of kind 1. |
| 16 | 4096×1024 | 16384 | 80 | The token count of kind 15 on the longest side that the code allows. |
| 17 | 1680×2512 | 16485 | 80 | The size of the FLUX 3 Klein posts. The grid is 105 x 157, both odd. |
| 18 | 1024×1024 | 4096 | 160 | A medium prompt at the square default. |
| 19 | 1024×1024 | 4096 | 240 | A long prompt at the square default. |
| 20 | 1024×1024 | 4096 | 320 | A longer prompt at the square default. |
| 21 | 1024×1024 | 4096 | 640 | A caption as long as the prompt upsampler writes. Image, text and total are multiples of 128. |
| 22 | 832×1216 | 3952 | 160 | A medium prompt at the most posted size. |
| 23 | 832×1216 | 3952 | 320 | A long prompt at the most posted size. |
| 24 | 1344×768 | 4032 | 320 | Image and text together are 4352 tokens, exactly 34 x 128, reached through the text length. |

`python -m targets.flux3_klein.make_cases` draws the hidden cases of the kinds of `cases/practice.json`, which it keeps unless given `--new-practice`, and fits each prompt to its text length with the model's own tokenizer, in a paid Modal CPU sandbox that it asks to start, unless given `--yes`. `python -m targets.flux3_klein.make_cases table` prints this table.

Not in the set:

- 21:9 and 1:2. They are under 1% of posts and add no new token arithmetic.
- Sizes above 4.2 megapixels. Most such posts are upscaled after generation.
- Sizes that are not multiples of 16. The model refuses them.

### Where the shares of posts come from

A sample of 43,000 safe-for-work images that 3,677 users posted on Civitai in two days, read on 2026-11-20.

| | Share of images |
| --- | --- |
| Square | 15% |
| Portrait | 68% |
| Landscape | 17% |

- The most posted sizes are 832×1216, 1024×1024 and 1024×1536.
- The sample has 1,677 different sizes, and 90 of them cover 80% of the images.
- About half of the images are near 1 megapixel, a quarter are from 1.3 to 2.5 megapixels, and a quarter are larger. Posts include upscaled images, so the share of large sizes is an upper bound.
- FLUX 3 Klein has 395 images in the sample, from 2 users.
- Civitai shows what people post, not every request that they make.
