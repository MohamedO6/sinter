# torch.compile and CUDA graphs

Sources read 2026-11-19. They are the PyTorch 2.15 docs. The starting code of FLUX 3 Image Klein pins `torch==2.11.0`, so check a detail against that version before you rely on it.

- [compile]: https://docs.pytorch.org/docs/2.15/generated/torch.compile.html
- [trouble]: https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_troubleshooting.html
- [faq]: https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_faq.html
- [graphs]: https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_cudagraph_trees.html
- [cache]: https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html
- [cache-config]: https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_configuration_tutorial.html

## Modes

All from [compile].

| Mode | What it does |
| --- | --- |
| `default` | A balance of speed and compile overhead. |
| `reduce-overhead` | Uses CUDA graphs. Uses more memory. Works only for graphs that run on CUDA alone and do not mutate their inputs. |
| `max-autotune` | Autotunes matmuls with Triton or templates. Turns CUDA graphs on by default on a GPU. |
| `max-autotune-no-cudagraphs` | The same autotuning without CUDA graphs. |

`torch._inductor.list_mode_options()` prints the exact settings of each mode.

## Graph breaks

From [trouble] and [faq].

- Causes: control flow that depends on data, `.item()`, unsupported builtins or C extensions, and print or logging calls.
- To see them: `TORCH_LOGS=graph_breaks`, `torch._dynamo.explain`, `fullgraph=True` (which raises an error at a break), or `tlparse` with `TORCH_TRACE`.

## Recompiles

From [trouble] and [faq].

- Causes: a guard fails because a tensor shape changed, or because a Python int or float argument changed. The compiler treats those arguments as constants.
- To see them: `TORCH_LOGS=recompiles`, `recompiles_verbose`, or `guards`.
- After 8 recompiles of one function, PyTorch falls back to eager mode for it.

## CUDA graphs

From [graphs] and [compile].

- A CUDA graph cannot capture arbitrary control flow, a host-device sync such as `.item()`, CPU operations, or operations on more than one device.
- The arguments and their memory addresses are fixed.
- A graph that mutates an eager input is skipped.
- Each input shape gets its own recording. The first call with a shape is a warmup.
- `TORCH_LOGS=perf_hints` reports why a graph was skipped.

## Compile caches

From [cache] and [cache-config].

- The on-disk caches are on by default, in `TORCHINDUCTOR_CACHE_DIR` (default `/tmp/torchinductor_<user>`).
- `TORCHINDUCTOR_FX_GRAPH_CACHE` and `TORCHINDUCTOR_AUTOGRAD_CACHE` control two of them.
- `torch.compiler.save_cache_artifacts()` and `load_cache_artifacts()` move a cache between processes or hosts.
- A cache is valid only with the same PyTorch version, the same Triton version, and the same GPU.
- Ahead-of-time compile options: not read.
