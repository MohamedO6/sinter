# Layout

- `harness/`: the harness. Nothing in it is specific to one model.
  - `harness/gpu/`: the part that runs on the GPU box. It has no Modal code.
- `targets/<name>/`: one model. [Add a target](add-a-target.md) lists the files of a target.
  - `targets/flux3_klein/`: FLUX 3 Image Klein.
  - `targets/ming_image_02_design/`: Ming-Image-0.2-Design, text to image in RGBA. Its images have an alpha channel, which the comparison counts like a color.
  - `targets/fake_llm/`: a tiny language model that runs on a CPU, for tests of the harness on a target that is not an image model. A case has a batch, prompt tokens and new tokens, the output is the float scores of the new tokens, and its four layers are its single steps. Its limits are set by hand below a reordering, and its step limits come from its calibration.
  - `targets/ergo/`: Amazon Ergo, a 64-layer mixture of experts. A test runs layers 2 and 3 on one B200.
  - `targets/qwen/`: Qwen 3.8 27B, 64 layers of gated attention and Gated DeltaNet. A test runs the whole model on one B200.
  - `targets/shared/`: code that targets share, which the harness ships with every target. `llm.py` is the adapter of a language model served as an engine serves it: a batch of prompts, then decode steps with a cache. A model's adapter names only its start code, its weights, its tokens and its memory budget. The harness core does not import it.
  - `targets/fake/`: a tiny model that runs on a CPU, for tests of the harness. It takes 8 steps from seeded noise, and it offers them as single steps. Its step limits come from its calibration, against hand-set pixel limits that a reordering leaves. It times an image by counting the pixels that it computes, so a time is the same on every run.
- `tests/`: run them with `.venv/bin/python -m pytest`.
- `knowledge/`: the knowledge base that the agent reads; [`knowledge/README.md`](../knowledge/README.md) holds its rules.
- `docs/`: these pages.

`targets/<name>/workloads/` holds the workloads of a target. `targets/flux3_klein/README.md` lists the 24 kinds of the default workload of FLUX 3 Image Klein, and `targets/ming_image_02_design/README.md` the 7 kinds of Ming-Image-0.2-Design. `targets/ergo/README.md` and `targets/qwen/README.md` list their kinds of workload.

## Where things live

- Features of the harness, and the ones it removed: [`FEATURES.md`](../FEATURES.md).
- Bugs and future features: GitHub issues.
- Run results: the store.
