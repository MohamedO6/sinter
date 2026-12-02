# FLA kernels

Part of [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (FLA) 0.6.0, under the MIT
license in `LICENSE`: the Triton kernels of the chunked and the one-token gated delta rule, and of the gated RMS
norm, which transformers 5.25.0 runs for Qwen 3.8 on a GPU.

The source is `build/torch-cuda/` of the Hub kernel repository `kernels-community/fla` at revision
`cf71038b46ee0fee3585e3513a23388f7322ac57`: the `v3` branch, which `kernels==0.19.1` loads for transformers'
`version=3`. The files keep their paths. Every file is a verbatim copy except these, which are written here:

- `__init__.py` and the other package `__init__.py` files: they import only the copied files.
- `backends.py`: FLA's dispatch to other backends (TileLang, FlashQLA, Gluon), reduced to its fallback, the Triton
  function. The image has none of those backends, so FLA takes the same fallback.
- `ops/cp/`: stands in for FLA's context parallelism, which the delta rule calls only with a context.
