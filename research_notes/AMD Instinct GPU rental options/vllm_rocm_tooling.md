# vLLM on ROCm: images, memory fit, orchestration, fair comparison, benchmarks (as of 2026-10-27)

## Official vLLM ROCm container images, ROCm version, GPU support, Qwen3.x issues

### Takeaway
Use the upstream image `vllm/vllm-openai-rocm:v0.32.0` (pushed 2026-10-18; built on ROCm 7.2.3, PyTorch 2.13, AITER v0.1.24.post1, gfx942+gfx950 = MI300X/MI325X/MI350X/MI355X). AMD's `rocm/vllm` and `rocm/vllm-dev` are deprecated. Watch out: in v0.32.0, `VLLM_ROCM_USE_AITER` is off by default, and even with it on, vLLM still picks the slower `ROCM_ATTN` for MHA/GQA models such as Qwen, so pass `--attention-backend ROCM_AITER_FA` yourself.

### Cited Findings
- The vLLM v0.32.0 docs name `vllm/vllm-openai-rocm` as the official image, with `:latest` (stable) and `:nightly` tags. They say AMD's `rocm/vllm` and `rocm/vllm-dev` are deprecated in its favor, and that the official images went up on upstream Docker Hub on 2026-01-20. The deprecated AMD images use `/bin/bash` as entrypoint; the official one runs the OpenAI server — [vLLM v0.32.0 Docker docs](https://docs.vllm.ai/en/v0.32.0/deployment/docker/)
- The docs' run command for the ROCm image is `docker run --group-add=video --cap-add=SYS_PTRACE --security-opt seccomp=unconfined --device /dev/kfd --device /dev/dri --ipc=host -p 8000:8000 vllm/vllm-openai-rocm:<tag> --model ...` — [vLLM v0.32.0 Docker docs](https://docs.vllm.ai/en/v0.32.0/deployment/docker/)
- Docker Hub tags for `vllm/vllm-openai-rocm` (queried via the Hub API on 2026-10-27):
  - `v0.32.0` and `latest`, pushed 2026-10-18T10:33Z, plus `v0.32.0-base` and `latest-base`.
  - Earlier releases: `v0.31.0` (2026-10-04), `v0.30.0` (2026-09-22), `v0.29.0` (2026-09-09).
  - Daily nightlies come in two flavors, `nightly-rocm72-<sha>` and `nightly-rocm100-<sha>`, so a ROCm 10.0 build line exists next to the ROCm 7.2 one.
  - Model-specific tags include `qwen38-flash-next` (2026-08-26), `minimax-m31-flash`, `deepseekv41-flash-0909` and `glm53-flash`.
  - Source: [Docker Hub API: vllm/vllm-openai-rocm tags](https://hub.docker.com/v2/repositories/vllm/vllm-openai-rocm/tags?page_size=100&ordering=last_updated) ([tags page](https://hub.docker.com/r/vllm/vllm-openai-rocm/tags))
- At tag v0.32.0, `docker/Dockerfile.rocm_base` sets:
  - `BASE_IMAGE=rocm/dev-ubuntu-22.04:7.2.3-complete`
  - PyTorch from ROCm `release/2.13`, Triton `release/internal/3.8.x`
  - `AITER_BRANCH=v0.1.24.post1`, `MORI_BRANCH=v1.2.3.post1`
  - `PYTORCH_ROCM_ARCH=gfx90a;gfx942;gfx950;gfx1100;...`, which covers MI300X/MI325X (gfx942) and MI350X/MI355X (gfx950)
  - Source: [vllm v0.32.0 Dockerfile.rocm_base](https://github.com/vllm-project/vllm/blob/v0.32.0/docker/Dockerfile.rocm_base)
- The image is not pinned to that base: `docker/Dockerfile.rocm` defaults `BASE_IMAGE=rocm/vllm-dev:base`, and the image sets no `VLLM_ROCM_USE_AITER` ENV — [vllm v0.32.0 Dockerfile.rocm](https://github.com/vllm-project/vllm/blob/v0.32.0/docker/Dockerfile.rocm)
- AMD's ROCm docs "vLLM inference" page (latest) keeps its own table of `rocm/vllm` images. The newest is `rocm/vllm:rocm10.1.0_ubuntu24.04_py3.14-pytorch_2.13.0_vllm-0.29.0`, followed by vLLM 0.27.0 on ROCm 10.0.0 and vLLM 0.23.0 on ROCm 7.14.x. It has no v0.32.0 entry. It lists support for MI355X, MI350X, MI350P (gfx950) and MI325X, MI300X, MI300A (gfx942). Known issues: a tensorizer incompatibility (upgrade to 2.12.1) and long warmups on Radeon GPUs with v0.21–v0.25 — [ROCm docs: vLLM inference (latest)](https://rocm.docs.amd.com/en/latest/how-to/rocm-for-ai/inference/benchmark-docker/vllm.html)
- The ROCm 7.2.x docs (dated around Feb 2026) recommend the upstream docs.vllm.ai for the latest guides. Archived AMD perf-validation pages (vLLM 0.10.2 of 2025-10-06, vLLM 0.11.1 of 2025-11-03) say AITER is enabled by default in AMD's own images. STALE (2025): this applies to the AMD images, not the upstream image — [ROCm docs archive vLLM 0.11.1](https://rocm.docs.amd.com/en/docs-7.2.4/how-to/rocm-for-ai/inference/benchmark-docker/previous-versions/vllm-0.11.1-20251103.html)
- In v0.32.0 `vllm/envs.py`, `VLLM_ROCM_USE_AITER` defaults to `False`. Its sub-switches default to True once the master switch is on: `VLLM_ROCM_USE_AITER_LINEAR`, `_MOE`, `_RMSNORM`, `_MHA`, `_MLA`, `_TRITON_GEMM`, `_CUSTOM_AR`. `VLLM_ROCM_USE_SKINNY_GEMM` defaults to True and `VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT` to False — [vllm v0.32.0 envs.py](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/envs.py)
- In v0.32.0, `vllm/platforms/rocm.py::_get_backend_priorities()` adds `ROCM_ATTN` before `ROCM_AITER_FA` (unless a KV connector is used). The default pick is therefore `ROCM_ATTN` even when AITER MHA is enabled — [vllm v0.32.0 rocm.py](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/platforms/rocm.py)
- GitHub issue #46596 reports this exact behavior on MI300X/MI325X/MI355X: with `VLLM_ROCM_USE_AITER=1`, `ROCM_ATTN` is picked over `ROCM_AITER_FA` for MHA decode, which hurts attention-heavy paths. The test was Qwen3-VL-235B-FP8 on 8x MI300X. The bot closed it as stale on 2026-10-25 without a fix, which matches the v0.32.0 code — [vllm issue #46596](https://github.com/vllm-project/vllm/issues/46596)
- vLLM's ROCm attention-backend blog (2026-02-27) recommends `ROCM_AITER_FA` for MHA models, Qwen included. Its settings are `VLLM_ROCM_USE_AITER=1`, optionally `--attention-backend ROCM_AITER_FA`, and `VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT=1` for that backend's KV layout. Its benchmark scripts also used `SAFETENSORS_FAST_GPU=1`, `--async-scheduling` and `FULL_AND_PIECEWISE` graphs. On Qwen3-235B-A22B-FP8 TP8 (MI300X/MI325X/MI355X, ROCm 7.0, vLLM 0.14.0rc2), `ROCM_AITER_FA` gave 2.7–4.4x the output throughput of legacy `ROCM_ATTN`, and `TRITON_ATTN` was 1.08–1.36x slower. STALE-ish (Feb 2026, vLLM 0.14) — [vLLM blog: ROCm attention backends](https://vllm.ai/blog/2026-02-27-rocm-attention-backend)
- A GitHub issue search for "Qwen3.8 ROCm" and "qwen3.8 MI355X" in vllm-project/vllm found no open issues (searched 2026-10-27) — [vllm issues search](https://github.com/vllm-project/vllm/issues?q=qwen3.8+rocm)

### Inferences
- The tag to pin is `vllm/vllm-openai-rocm:v0.32.0`. It is the ROCm twin of `vllm/vllm-openai:v0.32.0` on NVIDIA, so the harness can run the same `vllm serve` and `vllm bench serve` CLI.
- The ROCm build in v0.32.0 is ROCm 7.2.3 (from the Dockerfile). The host driver (amdgpu/KFD) must support that userspace; a recent ROCm 7.x host driver is the safe pick. A ROCm 10.0 nightly line exists, but no release tag uses it.
- Suggested AMD arm flags for a dense GQA Qwen model:
  - `VLLM_ROCM_USE_AITER=1`, `--attention-backend ROCM_AITER_FA`, `VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT=1`
  - Log the selected attention backend from the server log in each run's metadata.
  - Also run an "out-of-the-box" arm with no env vars. That shows how much of the result comes from tuning.
- The `qwen38-flash-next` tag suggests Qwen3.8 has had ROCm attention. The tag name could point to a Flash/Next variant rather than the 27B dense model, so this is not confirmed.

### Gaps
- Exact Qwen3.8-27B architecture (layers, KV heads, head dim, any hybrid/linear attention), from model config: not verified, so the KV-per-token figures below use Qwen3-32B as a stand-in.
- No release notes found that list ROCm-specific fixes in v0.32.0.
- Not checked whether HIP-graph capture sizes or `--compilation-config` defaults differ on ROCm in v0.32.0.

## Memory fit and sweep range for Qwen3.8 27B BF16 (~54 GB)

### Takeaway
On one GPU, the model leaves about 110 GB for KV cache on MI300X, about 170 GB on MI325X and about 200 GB on MI355X. A sweep from 1 to 256 is comfortable on all three; 512 fits on MI325X/MI355X for short-to-medium contexts. The binding constraint is the NVIDIA side: one H100 80 GB leaves only about 10–15 GB of KV.

### Cited Findings
- MI355X: 288 GB HBM3E, 8 TB/s bandwidth, CDNA 4; the MI350X has the same design at lower board power. MI350-series ships only in 8-GPU platforms — [TechRadar](https://www.techradar.com/pro/amd-releases-details-of-288gb-mi355x-accelerator-80-percent-faster-than-mi325x-8tb-s-memory-bandwidth); [Tom's Hardware](https://www.tomshardware.com/tech-industry/artificial-intelligence/amd-reveals-core-specs-for-instinct-mi355x-cdna4-ai-accelerator-slated-for-shipping-in-the-second-half-of-2025)
- vLLM ROCm docker run needs `--ipc=host`, `/dev/kfd` and `/dev/dri` devices, and the `video` group — [vLLM v0.32.0 Docker docs](https://docs.vllm.ai/en/v0.32.0/deployment/docker/). These are host-level device mounts. Modal-style sandboxes with no device passthrough cannot provide them.

### Inferences
- These are back-of-envelope figures, not measured:
  - Assumptions: `--gpu-memory-utilization 0.9`, about 5 GB for activations and graphs, and a Qwen3-32B-like KV of about 256 KiB/token in BF16 (64 layers × 8 KV heads × 128 head dim × 2 for K and V × 2 bytes).
  - MI300X (192 GB): about 172 − 54 − 5 ≈ 113 GB of KV, or about 440k tokens. At 256 concurrent requests with about 1.5k tokens each, about 384k tokens are in use, which fits. At 512 × 1.5k the KV is near full and preemption is likely.
  - MI325X (256 GB): about 171 GB of KV, or about 670k tokens.
  - MI355X (288 GB): about 200 GB of KV, or about 780k tokens.
  - If Qwen3.8 uses fewer KV heads or a hybrid linear-attention layout, the capacity is larger.
- Sweep 1, 2, 4, …, 256 on all AMD parts, and add 512 on MI325X/MI355X. Set `--max-num-seqs` at or above the top concurrency (for example 512). The default can cap the batch silently, so record it in the run config. Keep `--max-model-len` the same on every arm.
- Record `num_gpu_blocks` / KV-capacity from the vLLM startup log for each GPU. Without it, a throughput plateau caused by KV preemption cannot be told apart from one caused by compute.

### Gaps
- No AMD-published guidance on NUMA or HIP-graph settings for vLLM v0.32.0 was found in this pass. Older AMD perf-validation pages (2025) recommended disabling NUMA auto-balancing (`sysctl kernel.numa_balancing=0`); that was not re-verified for 2026.
- No measured KV capacity for Qwen3.8-27B on any GPU was found.

## Orchestration tools that can launch AMD GPUs (Modal substitute)

### Takeaway
None of these is a drop-in Modal clone for AMD, because Modal itself is NVIDIA-only. dstack has the clearest first-class AMD support: Hot Aisle, AMD Developer Cloud, Runpod, Vultr, Kubernetes, Slurm and SSH fleets, with 2026 releases. SkyPilot supports AMD mainly through Kubernetes, and its RunPod and Shadeform catalog fetchers include MI300X. Shadeform is a single API across many clouds and lists Hot Aisle MI300Xx8. MI325X/MI355X support in any of these tools is not documented explicitly.

### Cited Findings
- dstack: README says it supports NVIDIA, AMD, Google TPU and Tenstorrent. Latest release is 0.22.5 (2026-10-22) — [dstack README](https://cdn.jsdelivr.net/gh/dstackai/dstack@master/README.md); [dstack releases (GitHub API)](https://github.com/dstackai/dstack/releases)
- dstack backends doc (© 2026):
  - Hot Aisle is a VM backend with MI300X. The `bm-mi300x-8` bare-metal type is experimental and needs `bare_metal: true`.
  - The Kubernetes backend detects AMD GPUs if the AMD GPU Operator is installed.
  - The Slurm backend examples include MI300X.
  - An AMD Developer Cloud backend (`amddevcloud`) exists.
  - The page does not mention MI325X/MI355X.
  - Source: [dstack backends](https://dstack.ai/docs/concepts/backends/)
- dstack blog posts cover AMD on Runpod ("first cloud provider to offer AMD GPUs through dstack"), Vultr (NVIDIA and AMD, MI300X), Hot Aisle (the first AMD-only backend), and DigitalOcean plus AMD Developer Cloud. Their exact dates were not confirmed in this pass — [dstack: AMD on Runpod](https://dstack.ai/blog/amd-on-runpod/); [dstack: Vultr](https://dstack.ai/blog/nvidia-and-amd-on-vultr/); [dstack: Hot Aisle](https://dstack.ai/blog/hotaisle/); [dstack: DigitalOcean & AMD Dev Cloud](https://dstack.ai/blog/digitalocean-and-amd-dev-cloud/)
- SkyPilot: latest release v0.14.1 (2026-10-19) — [SkyPilot releases](https://github.com/skypilot-org/skypilot/releases)
  - Cloud modules in master: aws, azure, cudo, do, fluidstack, gcp, hyperbolic, ibm, kubernetes, lambda, mithril, nebius, oci, paperspace, primeintellect, runpod, scp, seeweb, shadeform, slurm, ssh, vast, verda, vsphere, yotta — [skypilot sky/clouds](https://github.com/skypilot-org/skypilot/tree/master/sky/clouds)
  - "MI300X" appears in the catalog fetchers for RunPod, Shadeform and Seeweb and in `sky/provision/runpod/utils.py` (code search, 2026-10-27) — [fetch_runpod.py](https://github.com/skypilot-org/skypilot/blob/master/sky/catalog/data_fetchers/fetch_runpod.py); [fetch_shadeform.py](https://github.com/skypilot-org/skypilot/blob/master/sky/catalog/data_fetchers/fetch_shadeform.py)
  - The `examples/amd` directory (smoke test, mnist, minGPT DDP, RL) was last changed 2025-07-29 (STALE) — [skypilot examples/amd](https://github.com/skypilot-org/skypilot/tree/master/examples/amd)
- AMD's ROCm blog says SkyPilot auto-detects AMD Instinct GPUs on a connected Kubernetes cluster, with sample YAML `accelerators: MI300:1` — [AMD ROCm blog: SkyPilot](https://rocm.blogs.amd.com/ecosystems-and-partners/democratizing-multicloud-skypi/README.html)
- Crusoe's guide (Jan 2026) runs SkyPilot on Crusoe Managed Kubernetes with MI300X. It installs the AMD GPU operator and manually labels nodes `skypilot.co/accelerator=mi300x` — [Crusoe blog](https://www.crusoe.ai/resources/blog/running-ai-workloads-on-amd-gpus-with-skypilot)
- Shadeform: one API, CLI (`shade`) and MCP server across "30+ cloud providers". Instances are SSH-able VMs with an optional startup script or container — [Shadeform docs](https://docs.shadeform.ai/getting-started/introduction). Shadeform has a Hot Aisle MI300Xx8 instance listing — [Shadeform: Hot Aisle MI300Xx8](https://shadeform.ai/instances/hotaisle/MI300Xx8)
- Aggregator prices for MI300X (dates inconsistent; verify directly): Hot Aisle VMs $2.99/GPU/hr, Runpod $1.99–$2.39/hr; MI355X from $2.29/hr on a 36-month reservation — [getdeploying MI300X vs MI355X](https://getdeploying.com/gpus/amd-mi300x-vs-amd-mi355x); [getdeploying Hot Aisle vs Runpod](https://getdeploying.com/hotaisle-vs-runpod)

### Inferences
- Fastest path to a Modal-like workflow (launch, run a container, tear down):
  - dstack `task` with `image: vllm/vllm-openai-rocm:v0.32.0` on Hot Aisle or Runpod (MI300X), or an SSH fleet for any rented AMD box (MI325X/MI355X from a provider dstack does not cover).
  - dstack passes the AMD devices through for its AMD backends, so the harness needs no `/dev/kfd` plumbing.
- SkyPilot works if the provider is reached through RunPod or Shadeform with MI300X, or through Kubernetes or SSH node pools. MI355X likely needs SSH/Kubernetes mode.
- Shadeform's raw API is a good fit for "launch VM → docker run → upload to S3 → terminate" scripts and gives access to many AMD sellers. It has no task abstraction, so the harness would handle teardown and retries itself.

### Gaps
- Exact MI325X/MI355X SKUs per tool and backend were not documented in what was read.
- Dates of the dstack AMD blog posts were not confirmed.
- SkyPilot's RunPod/Shadeform AMD path was not verified end to end (only the catalog code was checked).

## Fair AMD vs NVIDIA comparison

### Takeaway
Use H200 (141 GB) as the main comparison for MI300X/MI325X, and B200 (180 GB) for MI355X. Single-GPU H100 80 GB is a poor comparison because 54 GB of weights leaves little KV cache. Keep the vLLM version, model revision, precision (BF16), max-model-len, max-num-seqs, workload and client settings identical. Record the attention backend, driver/ROCm/CUDA versions and clocks for each run.

### Cited Findings
- SemiAnalysis InferenceX publishes the "best validated stack per platform" and shows rankings changing quickly: after 2026-08-21, vLLM optimizations from Inferact and NVIDIA pushed B200 performance per dollar past MI355X on DeepSeek V4 Pro — [InferenceX blog](https://inferencex.semianalysis.com/blog/deepseek-v4-pro-agentx-mi355x-vs-b200-august); [InferenceX overview](https://inferencex.semianalysis.com/overview)
- Picking the wrong attention backend on ROCm (`ROCM_ATTN` vs `ROCM_AITER_FA`) changed throughput 2.7–4.4x in vLLM's own test — [vLLM blog](https://vllm.ai/blog/2026-02-27-rocm-attention-backend); [issue #46596](https://github.com/vllm-project/vllm/issues/46596)
- MXFP4 runs only on MI350X/MI355X in AMD's vLLM images — [ROCm docs archive](https://rocm.docs.amd.com/en/docs-7.2.4/how-to/rocm-for-ai/inference/benchmark-docker/previous-versions/vllm-0.11.1-20251103.html)

### Inferences
- Pitfalls:
  1. AMD and NVIDIA hosts are always different machines, so `bench run --paired` does not apply across vendors. Do repeated runs (3 or more) on each side, report the variance, and compare distributions, not single runs.
  2. Kernel paths differ: AITER, hipBLASLt and skinny GEMM on AMD; FlashAttention/FlashInfer and cuBLAS on NVIDIA. Log the chosen backends.
  3. Keep BF16 on both sides. FP8 formats differ (MI300 uses FNUZ e4m3; MI350/MI355 and Hopper/Blackwell use OCP e4m3), so FP8 results are not cleanly comparable.
  4. Clocks and power: AMD and NVIDIA boost behavior and power caps differ. Record `amd-smi metric` / `rocm-smi` and `nvidia-smi -q` output, and optionally fix the clocks (`amd-smi set --perf-determinism`, `nvidia-smi -lgc`). Many rentals do not allow clock control, so record what you can rather than skip it.
  5. Warm-up and graph capture: HIP-graph and torch.compile warmup can be longer on ROCm, so exclude startup from the measured windows.
  6. Host CPU and NUMA: tokenization and the scheduler run on the CPU. Note the CPU model and `numa_balancing`.
  7. Cost: compare $/Mtok using the actual rental price. Modal's per-second H100/H200/B200 pricing differs from AMD neoclouds' hourly or reserved pricing.
- Within the AMD arms, note that MI300X and MI325X are both gfx942 (MI325X has more and faster HBM3E). MI355X is gfx950 with a new architecture and its own kernel tuning, so its results reflect kernel maturity as much as hardware.

### Gaps
- No primary source was found on clock-locking limits at specific AMD rental providers.
- Modal's current B200/H200 pricing was not looked up in this pass.

## Community benchmarks (2026) to set expectations

### Takeaway
No independent 2026 benchmark of a ~30B dense model on vLLM across MI300X/MI325X/MI355X vs H100/H200/B200 was found. The 2026 evidence covers large MoE models and AMD's own Llama-3.3-70B results. It shows MI355X close to B200, with the leader changing between vLLM releases. Expect a ~27B dense BF16 model at low concurrency to track memory bandwidth (MI300X 5.3 TB/s vs H200 4.8 TB/s; MI355X 8 TB/s vs B200 8 TB/s), with software maturity deciding the outcome at high concurrency.

### Cited Findings
- Signal65 (third party; Aug 2026; 8-GPU cloud nodes, vLLM): Qwen3-Next-80B gave MI355X a median 1.27x throughput over B200, while Kimi-K2.6 favored B200 by a median 17% — [Signal65 exec summary 2](https://signal65.com/wp-content/uploads/2026/08/Signal65-Executive-Summary_AMD-Instinct-MI355X-vs-NVIDIA-B200-Inference-Evaluation-2.pdf); [Signal65 exec summary 1](https://signal65.com/wp-content/uploads/2026/08/Signal65-Executive-Summary_AMD-Instinct-MI355X-vs-NVIDIA-B200-Inference-Evaluation-1.pdf)
- InferenceX: on DeepSeek V4 Pro 8K/1K, at 100 tok/s/user, B200 delivered about 117 tok/s/GPU vs MI355X about 57, and B200 took the lead in performance per dollar after 2026-08-21 — [InferenceX blog](https://inferencex.semianalysis.com/blog/deepseek-v4-pro-agentx-mi355x-vs-b200-august)
- AMD (vendor, Dec 2025, STALE): MI355X vs B200 on vLLM showed up to 1.4x higher DeepSeek-R1 throughput and "competitive" Llama-3.3-70B results, with more optimizations planned — [AMD ROCm blog: Scaling AI inference on MI355X](https://rocm.blogs.amd.com/artificial-intelligence/scaling-ai-inference/README.html)
- InferenceMAX's original vLLM set had one dense model, Llama 3.3 70B (2025, STALE) — [vllm-project.github.io PR #93](https://github.com/vllm-project/vllm-project.github.io/pull/93.diff)

### Inferences
- For the 27B dense BF16 model, a rough expectation (not measured):
  - MI300X/MI325X is roughly level with H200 at low concurrency (bandwidth-bound decode).
  - At high concurrency, the AMD gap depends on the GEMM and attention kernels. It is possibly behind H200 with untuned defaults, and close with AITER FA enabled.
  - MI355X vs B200 is likely within about ±25%, with the sign depending on the vLLM version.
- These are hypotheses for the harness to test, not results.

### Gaps
- InferenceX dense-model data for 2026 was not reachable in this pass.
- No 2026 community (non-vendor) vLLM benchmarks of Qwen3-32B/27B-class dense models on MI300X or MI325X were found.
