# FLUX 3 Image Klein

- `code/`: the starting code. It is a copy of https://github.com/black-forest-labs/flux-3-image-klein at commit `bfc8889a4497f846416f253a3972a1941ac698b9`, without the `assets/` and `examples/` folders. Its license is `code/LICENSE` (Apache 2.0). A campaign edits a copy of this folder, and this folder makes the original images, so do not edit it.
- `adapter.py`: how the harness loads the model and makes one image.
- `runtime.json`: the GPU, the Python packages and the weight files of a run.
- `cases/practice.json`: the practice cases. The hidden cases are only in the store.
- `make_cases.py`: writes both sets of cases.

The weights have the FLUX Kommunity License v1.0.

## Wild cases

`python -m targets.flux3_klein.make_cases wild` writes them to the store, at `targets/flux3_klein/wild.json`. They are hidden cases in the sizes and prompt lengths of real requests: 15 image sizes and 4 prompt lengths, 25 pairs in all. Each pair has one case that warms the shape and one case that is timed. The weight of a timed case is the share of real requests that it stands for.

Run a folder of code against them with `harness submit --hidden-cases targets/flux3_klein/wild.json --candidate <folder>`. Make their original images first, with `harness originals --hidden-cases targets/flux3_klein/wild.json --groups hidden`.

The shares come from two public logs of image requests, read on 2026-11-20:

| | [DiffusionDB](https://huggingface.co/datasets/poloclub/diffusiondb) | [Midjourney messages](https://huggingface.co/datasets/vivym/midjourney-messages) |
| --- | --- | --- |
| Requests read | 2,000,000 (Stable Diffusion, 2022) | 1,000,000 (file `000020`, 2022-08 to 2023-08) |
| Square | 56.1% | 82.8% |
| Portrait | 24.4%, median ratio 1.38 | 8.2%, median ratio 1.5 |
| Landscape | 19.5%, median ratio 1.63 | 8.9%, median ratio 1.75 |
| Most used shapes after square | 2:3, 8:11, 3:2, 2:1, 4:5 | 2:3, 3:2, 16:9, 2:1, 7:4 |
| Prompt length in words: median, 95%, 99% | 22, 52, 68 | 12, 53, 155 |

- The aspect ratios of the two logs are blended and mapped to sizes of about 1 megapixel, in multiples of 16.
- The shares of the sizes that are not about 1 megapixel (512×512, 768×768, 1536×1536, 1920×1088, 2048×2048) are assumptions, 7% in total. The logs are from models with other native sizes, so they do not say how often people ask this model for another pixel count.
- The prompt lengths are about 15, 40, 90 and 200 words, with shares of 60%, 32%, 7% and 1%.
- Not covered: the captions of the prompt upsampler in their real share. The 200-word length stands in for them.
