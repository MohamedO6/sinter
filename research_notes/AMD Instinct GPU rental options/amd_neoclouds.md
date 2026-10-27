# AMD Instinct GPU neoclouds (MI300X / MI325X / MI350X / MI355X), status late Oct 2026

Research date: 2026-10-27. "Seen" dates below are the date the source page showed or the date this research fetched it. The workload is a 27B BF16 model (~54 GB). It fits on one GPU of any of these models: MI300X has 192 GB, MI325X has 256 GB, and MI355X has 288 GB (memory sizes from [DigitalOcean pricing](https://www.digitalocean.com/pricing/gpu-droplets) and [Hot Aisle pricing](https://hotaisle.xyz/pricing/)).

Method limits: the research used 17 tool calls. Vultr's own pages and gpus.io returned HTTP 403, and tensorwave.com/pricing returned 404. Many providers on the list were not checked one by one (see Gaps). Several numbers come from price aggregators (computeprices.com, getdeploying.com, amcompute.com). These are secondary sources, and they sometimes disagree with each other or with the provider page.

## Which providers rent a single MI300X / MI325X / MI355X on demand, self-serve, and at what price?

### Takeaway
Two providers publish a self-serve, on-demand 1-GPU AMD price on their own pages: DigitalOcean (MI300X at $2.59/GPU-hr and MI325X at $3.80/GPU-hr, billed per second) and Hot Aisle (MI300X at $2.99/GPU-hr, billed per minute, with an API and CLI). For MI355X, the only 1-GPU on-demand listing found is Daytona, through an aggregator, at $5.99 to $8.04/hr, with stock unverified. Aggregators also list cheaper 1x MI300X marketplace offers (OpenRelay $1.99, Runpod $2.39 but out of stock).

### Cited Findings

**DigitalOcean (GPU Droplets). The cheapest self-serve on-demand 1x MI300X on a first-party page.**
- MI300X: $2.59/GPU-hr on demand, in 1-GPU or 8-GPU Droplets, 192 GB, with 20 vCPU and 240 GiB RAM per GPU — [DigitalOcean GPU Droplet pricing](https://www.digitalocean.com/pricing/gpu-droplets) (seen 2026-10-27)
- MI325X: $3.80/GPU-hr on demand, in 1-GPU or 8-GPU Droplets, 256 GB, with 20 vCPU and 164 GiB RAM — [DigitalOcean GPU Droplet pricing](https://www.digitalocean.com/pricing/gpu-droplets) (seen 2026-10-27)
- MI350X: no on-demand price. Reserved is $4.76/GPU-hr and spot is $2.46/GPU-hr — [DigitalOcean GPU Droplet pricing](https://www.digitalocean.com/pricing/gpu-droplets) (seen 2026-10-27)
- MI355X: spot only, at $2.97/GPU-hr, in an 8-GPU configuration — [DigitalOcean GPU Droplet pricing](https://www.digitalocean.com/pricing/gpu-droplets) (seen 2026-10-27); confirmed by [getdeploying MI355X](https://getdeploying.com/gpus/amd-mi355x) (DO 8x spot $2.97, checked 2026-10-26)
- Billing is per second, with a 5-minute minimum. A powered-off Droplet is still billed until you destroy it. Reserved plans need a 12-month contract through sales. Spot Droplets can be reclaimed, and DigitalOcean aims to give at least 2 hours' notice — [DigitalOcean GPU Droplet pricing](https://www.digitalocean.com/pricing/gpu-droplets) (seen 2026-10-27)
- The pricing page says nothing about approval or quota for GPU Droplets — [DigitalOcean GPU Droplet pricing](https://www.digitalocean.com/pricing/gpu-droplets). Whether a new account needs a quota raise was not checked (see Gaps).
- MI325X 1x reserved (12 months) is $2.88/GPU-hr — [getdeploying MI325X](https://getdeploying.com/gpus/amd-mi325x) (checked 2026-10-26)
- MI300X 1-year reserved is $1.91/GPU-hr — [amcompute MI300X](https://www.amcompute.com/gpu-cloud-prices/mi300x) (checked 2026-10-17)

**Hot Aisle. An AMD specialist with self-serve 1x MI300X VMs. The product is still live.**
- Small plan: 1x MI300X VM at $2.99/GPU-hr, with 192 GB HBM3, 8 or 13 CPU cores, 224 GB RAM, and 12 TB NVMe — [Hot Aisle pricing](https://hotaisle.xyz/pricing/) (seen 2026-10-27)
- Medium plan: 2x or 4x MI300X VM at $2.99/GPU-hr. Large plan: 8x MI300X bare metal at $3.39/GPU-hr — [Hot Aisle pricing](https://hotaisle.xyz/pricing/) (seen 2026-10-27); matched by [computeprices MI300X](https://computeprices.com/gpus/mi300x) (updated 2026-10-25)
- VMs and bare metal are both billed per minute. Credits are prepaid: "Create your team, add credits, and provision AMD GPU compute in under 60 seconds" — [Hot Aisle pricing](https://hotaisle.xyz/pricing/)
- You provision through a terminal UI, an API, or a CLI, "without a sales handoff" — [Hot Aisle pricing](https://hotaisle.xyz/pricing/) (page metadata)
- No free credits are listed. The pricing page mentions MI355X only in its metadata and gives no MI355X price — [Hot Aisle pricing](https://hotaisle.xyz/pricing/)

**Aggregator listings of other 1-GPU offers (secondary sources; not checked on the provider pages)**
- MI300X 1x: OpenRelay $1.99 (community and verified), Runpod Secure Cloud $2.39 (out of stock), Seeweb $2.63, Aquanode $3.29 (out of stock), Crusoe $3.45, Spheron $3.59, Fluence Cloud VM $3.95, Oracle Cloud $6.00 (all updated 2026-10-22 to 2026-10-27) — [computeprices MI300X](https://computeprices.com/gpus/mi300x)
- Seeweb (Europe) MI300X on demand: €2.35 (~$2.64)/GPU-hr. Reserved: €2.23 for 3 months, €2.12 for 6 months, €2.00 for 1 year — [amcompute MI300X](https://www.amcompute.com/gpu-cloud-prices/mi300x) (checked 2026-10-17)
- Core42/G42 MI300X on demand "from" $3.50 — [amcompute MI300X](https://www.amcompute.com/gpu-cloud-prices/mi300x) (checked 2026-10-17)
- MI355X 1x at Daytona: on-demand $5.99 (GPU-only) or $8.04; spot $3.44 (GPU-only) or $4.63. Availability is "Not reported" — [getdeploying MI355X](https://getdeploying.com/gpus/amd-mi355x) (checked 2026-10-27)
- gpus.io reportedly shows a TensorWave MI355X ×1 row at $2.95/GPU-hr (€2.58 on the Spanish page). This comes only from a search-result summary, because gpus.io returned 403 — [gpus.io MI355X](https://gpus.io/en/gpus/mi355x). Other sources contradict it and describe TensorWave MI355X as 8-GPU nodes on contract (see the next question).
- Aggregators report the MI300X floor price differently: computeprices gives $1.99 (OpenRelay), amcompute gives $2.59 on-demand (DigitalOcean) with a $3.45 median across 5 providers, and the search summaries cite a $1.71 TensorWave figure that I could not confirm — [computeprices MI300X](https://computeprices.com/gpus/mi300x); [amcompute MI300X](https://www.amcompute.com/gpu-cloud-prices/mi300x)

### Inferences
- For a scripted vLLM benchmark lasting a few hours on one GPU, the two most dependable paths are DigitalOcean 1x MI300X ($2.59/hr, per-second billing, first-party price) and Hot Aisle 1x MI300X ($2.99/hr, per-minute billing, API/CLI). A 4-hour run costs about $10 to $12 on either, plus storage.
- With DigitalOcean, destroy the Droplet after each run, because a powered-off Droplet is still billed.
- For a single MI325X, DigitalOcean at $3.80/hr is the only first-party on-demand 1x price found.
- For a single MI355X, no reliable first-party on-demand 1x offer was found. Daytona is the only listing, its stock is unverified, and it costs 2 to 3 times as much as MI300X.
- The marketplace offers (OpenRelay, Spheron, Fluence, Aquanode) are cheaper or comparable. Their reliability and ROCm images are unknown, and Runpod and Aquanode show out of stock.

### Gaps
- DigitalOcean: whether a new account can launch an MI300X Droplet right away or needs a GPU quota or limit raise. The API, Terraform, and doctl support for AMD GPU Droplets was not checked against current docs.
- Hot Aisle: the current sign-up steps (KYC or approval) and any minimum credit purchase. The search index found nothing about this, and the pricing page mentions neither.
- No free trial credits were confirmed for any provider.
- OpenRelay, Daytona, Fluence, and Spheron were not checked on their own sites.

## Which providers require 8x nodes or sales contact, and what is the cheapest path to one AMD GPU for a few hours?

### Takeaway
TensorWave, Crusoe (on its own page), Vultr (on-demand and spot), Oracle MI355X, Azure, Cirrascale, Neysa, Bentaus, and Cyfuture are 8-GPU nodes, reserved contracts, or sales-quoted. Of these, only Vultr publishes on-demand rates (MI300X $3.99/GPU-hr on 8x). The cheapest path to one AMD GPU for a few hours is DigitalOcean 1x MI300X at $2.59/hr, or Hot Aisle 1x MI300X at $2.99/hr if you want per-minute billing from an AMD specialist with a CLI and API.

### Cited Findings

**TensorWave**
- Its pricing page (tensorwave.com/pricing) returned 404 on 2026-10-27, and the site shows "Book A Call" — [TensorWave pricing URL](https://tensorwave.com/pricing)
- Bare-metal MI355X "from $2.95 per GPU-hour, typically on 8-GPU nodes"; Reserved Inference "from $1.50/GPU-hr"; long-term reservations of 6 months to 3 years are negotiated — [rfp.wiki TensorWave vs Voltage Park](https://www.rfp.wiki/artificial-intelligence/ai-infrastructure-platforms/tensorwave/voltage-park) ("Verified Aug 25, 2026", secondary source)
- getdeploying lists TensorWave MI355X as 8x OAM, Custom, $2.95/GPU-hr (checked 2026-08-31; stale) — [getdeploying MI355X](https://getdeploying.com/gpus/amd-mi355x). It also lists MI325X as 8x Custom (contract) at $2.25/GPU-hr (checked 2026-08-31; stale) — [getdeploying MI325X](https://getdeploying.com/gpus/amd-mi325x)
- A getdeploying comparison says TensorWave publishes no list prices and quotes 8x nodes on request — [getdeploying geodd vs tensorwave](https://getdeploying.com/geodd-vs-tensorwave)

**Crusoe**
- The Crusoe pricing page shows "Contact sales" for MI355X (288 GB) and MI300X (192 GB). Reserved capacity is through sales. The page also lists self-serve dedicated *endpoints* (not raw GPUs) on MI355X at $7.70/GPU-hr — [Crusoe pricing](https://www.crusoe.ai/cloud/pricing) (seen 2026-10-27)
- Conflict: computeprices lists Crusoe MI300X at $3.45 for 1x (updated 2026-10-22) — [computeprices MI300X](https://computeprices.com/gpus/mi300x). amcompute lists Crusoe MI300X on-demand at $3.45 for 8 GPUs — [amcompute MI300X](https://www.amcompute.com/gpu-cloud-prices/mi300x). getdeploying lists Crusoe MI355X 8x as "On request" — [getdeploying MI355X](https://getdeploying.com/gpus/amd-mi355x)

**Vultr** (vultr.com pages returned 403, so these figures come from secondary sources)
- MI300X: on-demand $3.99/GPU-hr on 8 GPUs, and spot $1.85/GPU-hr on 8 GPUs — [amcompute MI300X](https://www.amcompute.com/gpu-cloud-prices/mi300x) (checked 2026-10-17)
- MI355X: the Vultr product page advertises "from $2.29/GPU/hr", which is the price for a 48-month contract (from a search-result summary of [Vultr MI355X](https://www.vultr.com/products/cloud-gpu/amd-mi355x/)). getdeploying lists Vultr MI355X 8x spot at $2.59/GPU-hr, out of stock (checked 2026-10-27) — [getdeploying MI355X](https://getdeploying.com/gpus/amd-mi355x)
- MI325X: 8x spot at $2.00/GPU-hr, out of stock (checked 2026-10-27) — [getdeploying MI325X](https://getdeploying.com/gpus/amd-mi325x)
- Conflict: computeprices labels the $2.59 (MI355X) and $2.00 (MI325X) 8x rates as "on-demand" (last updated 2026-08-05; stale) — [computeprices Vultr MI355X](https://computeprices.com/providers/vultr/gpus/mi355x), [computeprices Vultr MI325X](https://computeprices.com/providers/vultr/gpus/mi325x). getdeploying labels the same rates as spot.
- A third-party listing shows Vultr MI355X as an 8-GPU dedicated plan — [whtop Vultr MI355X](https://www.whtop.com/amp/plans/vultr.com/137653)

**Other 8x, reserved, or hyperscaler offers**
- Oracle Cloud MI355X: BM.GPU.MI355X.8, on-demand $8.60/GPU-hr ($68.80/hr per node) — [getdeploying MI355X](https://getdeploying.com/gpus/amd-mi355x) (checked 2026-10-26). Oracle MI300X is listed as 1x at $6.00 — [computeprices MI300X](https://computeprices.com/gpus/mi300x)
- Azure ND MI300X v5 (eastus2): $6.00/GPU-hr on 8 GPUs — [computeprices MI300X](https://computeprices.com/gpus/mi300x) (updated 2026-10-27)
- Cirrascale MI300X on 8 GPUs, reserved only: $3.85 for 1 month, $3.66 for 3 months, $3.47 for 6 months, $3.08 for 1 year — [amcompute MI300X](https://www.amcompute.com/gpu-cloud-prices/mi300x) (checked 2026-10-17)
- Neysa (APAC) MI300X: $2.22/GPU-hr on a 3-year reservation, 8 GPUs — [amcompute MI300X](https://www.amcompute.com/gpu-cloud-prices/mi300x)
- MI325X: Bentaus 8x at $2.25 on demand (not verified in stock) or $1.95 reserved, checked 2026-08-31 (stale); Cyfuture AI 8x at $3.04 on demand or $1.49 on a 12-month reservation, checked 2026-10-26 — [getdeploying MI325X](https://getdeploying.com/gpus/amd-mi325x)
- Nscale, OneSource Cloud, and Sharon AI list MI300X but publish no price — [amcompute MI300X](https://www.amcompute.com/gpu-cloud-prices/mi300x)
- getdeploying has no MI355X listing for Nscale, Lambda, Nebius, or CoreWeave, and the search found no AMD offering from them — [getdeploying MI355X](https://getdeploying.com/gpus/amd-mi355x)

### Inferences
- Cheapest path for a few hours on one GPU:
  1. DigitalOcean 1x MI300X at $2.59/hr.
  2. Hot Aisle 1x MI300X at $2.99/hr, billed per minute, from an AMD specialist with an API and CLI.
  3. For MI325X, DigitalOcean 1x at $3.80/hr.
- An 8x node for a single-GPU benchmark costs at least 8 times as much per hour. For example, Vultr MI300X on demand is about $31.92/hr, and Hot Aisle 8x bare metal is $27.12/hr.
- Spot or 8x MI355X at $2.59 to $2.97/GPU-hr (Vultr, DigitalOcean) looks cheap per GPU, but you must take the whole 8-GPU node and the capacity can be reclaimed. Vultr was out of stock on 2026-10-27.
- A market-wide trend figure from getdeploying shows MI355X on-demand rising from $2.59 to $8.60/hr since Oct 2025. This mostly reflects which listings exist (the Oracle 8x listing), not a like-for-like price rise. Treat it with caution.

### Gaps
- Not researched individually because of the tool-call budget: Aethir, Denvr, IREN, Hyperbolic, Nebius, CoreWeave, Lambda, Voltage Park, Massed Compute, Sesterce, Scaleway, OVHcloud, Ori, Fluidstack, and Lamini. Their AMD offerings and prices as of Sep–Oct 2026 are unknown from this research. They did not appear in the aggregator listings for MI300X, MI325X, or MI355X that were fetched, except as noted above.
- I could not confirm Vultr's on-demand MI325X and MI355X rates, or whether Vultr sells fewer than 8 GPUs, because vultr.com returned 403.
- I could not see a current TensorWave price on its own site, because the pricing page returned 404.
- Nscale has no public MI300X price, and its terms (sales or self-serve) were not checked.
- Terraform providers, VM vs bare-metal type, and sign-up friction (KYC or minimum spend) were not checked for most of these providers.
