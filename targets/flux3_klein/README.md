# FLUX 3 Image Klein

- `code/`: the starting code. It is a copy of https://github.com/black-forest-labs/flux-3-image-klein at commit `bfc8889a4497f846416f253a3972a1941ac698b9`, without the `assets/` and `examples/` folders. Its license is `code/LICENSE` (Apache 2.0). A campaign edits a copy of this folder, and this folder makes the original images, so do not edit it.
- `adapter.py`: how the harness loads the model and makes one image.
- `runtime.json`: the GPU, the Python packages and the weight files of a run.
- `cases/practice.json`: the practice cases. The hidden cases are only in the store.
- `make_cases.py`: writes both sets of cases.

The weights have the FLUX Kommunity License v1.0.
