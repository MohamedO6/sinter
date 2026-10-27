# AMD Instinct GPU rental: marketplaces, per-GPU clouds, and RunPod (status as of 2026-10-27)

Research date: 2026-10-27. Each claim gives the date the source saw it. Any data older than Sep 2026 is marked STALE.

## Which providers rent an AMD Instinct GPU on-demand today, and at what price?

### Takeaway
Few providers rent a single AMD Instinct GPU on-demand with self-serve sign-up. Three list a 1x MI300X: DigitalOcean ($2.59/GPU-hr, 1x MI300X or 1x MI325X at $3.80, per-second billing), Hot Aisle ($2.99/GPU-hr, 1x VM, per-minute billing, API/CLI) and Spheron ($3.59/GPU-hr, 1x). On 2026-10-27, getdeploying.com showed Hot Aisle's 1x/2x/4x MI300X as out of stock and had no stock data for DigitalOcean. All other MI300X/MI355X capacity I found is in 8-GPU nodes (Azure, Oracle, Crusoe, Vultr, TensorWave, Cirrascale, Cyfuture), is spot only, or needs a sales contact. I found no current AMD listings on the GPU marketplaces (Vast.ai, Shadeform, TensorDock, Cudo, Hyperbolic, Prime Intellect, SF Compute, Lambda, Together, Massed Compute, JarvisLabs, Genesis Cloud).

### Cited Findings
**Single-GPU, on-demand, self-serve**
- **DigitalOcean GPU Droplets.** The pricing page shows prices "effective August 1, 2026"; fetched 2026-10-27.
  - MI300X: 1x or 8x on-demand at $2.59/GPU-hr. A 12-month reserved rate of $1.91 goes through sales.
  - MI325X: 1x or 8x on-demand at $3.80/GPU-hr. A 12-month reserved rate is $2.88.
  - MI350X: reserved ($4.76) and 8x spot ($2.46) only. MI355X: spot only ($2.97), 8x. Neither has an on-demand price.
  - Billing is per second with a 5-minute minimum. A powered-off Droplet is still billed until you destroy it.
  - On-demand access is through the normal sign-up. The page states no other restriction.
  - Source: [DigitalOcean GPU Droplet pricing](https://www.digitalocean.com/pricing/gpu-droplets)
- getdeploying.com shows DigitalOcean 1x MI300X on-demand at $2.59, with stock "not reported" and "not verified as in stock", checked 2026-10-26 — [getdeploying MI300X](https://getdeploying.com/gpus/amd-mi300x)
- **Hot Aisle.** The pricing page has no date; fetched 2026-10-27.
  - 1x MI300X VM ("Small": 8 or 13 vCPU, 224 GB RAM) at $2.99/GPU-hr. 2x and 4x VMs are also $2.99/GPU-hr. 8x bare metal is $3.39/GPU-hr.
  - Billing is "by the minute".
  - The page says: "Create your team, add credits, and provision AMD GPU compute in under 60 seconds", through the "terminal UI, API, or CLI without a sales handoff".
  - The page does not say whether KYC is required.
  - Source: [Hot Aisle pricing](https://hotaisle.xyz/pricing/)
- Hot Aisle 1x, 2x and 4x MI300X on-demand ($2.99) and 8x reserved ($3.39) all showed **Out of stock** at 2026-10-27 06:40 UTC — [getdeploying MI300X](https://getdeploying.com/gpus/amd-mi300x)
- **Spheron.** 1x or 2x MI300X on-demand at $3.59/GPU-hr. Billing is per minute with a 20-minute minimum on 1x. The rate was seen 2026-10-26, and Spheron said 1x/2x was self-serve and available on 2026-09-17. Spheron is the vendor here (a competitor), so treat this as self-reported — [Spheron MI300X rental](https://www.spheron.network/gpu-rental/mi300x/), [Spheron pricing blog](https://www.spheron.network/blog/amd-mi300x-mi355x-pricing-2026/)
- **RunPod.** 1x MI300X Secure Cloud on-demand is listed at $2.39 but was **Out of stock** at 2026-10-27 07:15 UTC. See the RunPod section below — [getdeploying MI300X](https://getdeploying.com/gpus/amd-mi300x)

**8-GPU nodes only, spot, or sales**
All rows below are from [getdeploying MI300X](https://getdeploying.com/gpus/amd-mi300x), checked 2026-10-22 to 2026-10-27 unless the row says otherwise.

| Provider | Offering | Price per GPU-hr | Status |
|---|---|---|---|
| Azure | 8x on-demand | $7.86 | Spot is $1.76 |
| Oracle | 8x on-demand (BM.GPU.MI300X.8) | $6.00 | |
| Crusoe | 8x on-demand | $3.45 | Listed as sold out, 2026-10-22 |
| Cyfuture AI | 8x on-demand | $2.79 | |
| Cirrascale | 8x, monthly or longer reservations only | $3.12–$3.91 | |
| Vultr | 8x MI300X spot | $1.85 | Out of stock |
| TensorWave | 8x, quote-driven | $1.71 | STALE: checked 2026-08-31 |
| Denvr | 8x | Price on request | Waitlist |

- Azure's 8x VM needs a quota request — [Spheron pricing blog](https://www.spheron.network/blog/amd-mi300x-mi355x-pricing-2026/) (STALE: 2026-08-16)
- MI355X prices are all STALE (2026-08-21). None is a 1x on-demand offer — [Spheron pricing blog](https://www.spheron.network/blog/amd-mi300x-mi355x-pricing-2026/)
  - Oracle: 8x on-demand at $8.60/GPU-hr.
  - Vultr: preemptible at $2.59.
  - DigitalOcean: spot-only public preview at $4.50.
  - TensorWave: $2.95 quote anchor.
  - Crusoe: contact sales.
- Thunder Compute's MI300X price list was updated 2026-09-14 and reviewed 2026-10-01. It gives: TensorWave $1.71 (quote, from an 8x node), RunPod $2.39, DigitalOcean $2.59, Crusoe $3.45, Vultr $3.99, Azure $6.00, Oracle $6.00 — [Thunder Compute blog](https://www.thundercompute.com/blog/amd-mi300x-pricing)
- cloud-gpus.com lists the providers that rent AMD Instinct as of 2026-10-09: Vultr, TensorWave, Oracle, DigitalOcean, Crusoe, Hot Aisle, RunPod, Seeweb and Cirrascale. It also lists AMD Developer Cloud, which includes $100 in credits for some use cases. The page does not list Vast.ai, TensorDock, Shadeform, Cudo, Hyperbolic, Prime Intellect or Lambda — [cloud-gpus.com AMD](https://cloud-gpus.com/amd-gpus/)
- One market index puts the October 2026 median on-demand MI300X price at $2.99/GPU-hr, up about 47% in 90 days. This came from a search-result summary; I did not fetch the index itself — [getdeploying MI300X](https://getdeploying.com/gpus/amd-mi300x)

**Marketplaces with no AMD listing found**
- **Vast.ai:** "no MI300X listings as of March 2026" (STALE). I found no newer source — [deploybase.ai](https://deploybase.ai/articles/amd-mi300x-price)
- **Shadeform:** shadeform.ai/pricing redirects to shadeform.com/pricing, which returned HTTP 404 on 2026-10-27. Searches found no Shadeform MI300X listing.
- **TensorDock, Cudo, Hyperbolic, Prime Intellect, SF Compute, Massed Compute, Lambda, Together, JarvisLabs, Genesis Cloud, Lepton:** none appear in the getdeploying 11-provider MI300X list (2026-10-27) or on the cloud-gpus.com AMD page (2026-10-09). My searches found no AMD listing for any of them — [getdeploying MI300X](https://getdeploying.com/gpus/amd-mi300x), [cloud-gpus.com AMD](https://cloud-gpus.com/amd-gpus/)

### Inferences
- For a 1x vLLM benchmark of a 27B BF16 model (~54 GB on a 192 GB MI300X), DigitalOcean 1x MI300X ($2.59/hr, per-second billing, API via `doctl`) is the most practical self-serve option. Hot Aisle ($2.99/hr, per-minute billing, API/CLI) is the second choice when it has stock.
- DigitalOcean is a VM (Droplet) and Hot Aisle 1x is a VM. Both give root and Docker, so the `rocm/vllm` container can run directly.
- A DigitalOcean 1x MI325X ($3.80/hr) would also work. MI350X and MI355X are not available as 1x on-demand anywhere I found.
- Stock is the main constraint. Several 1x offers (RunPod, Hot Aisle) showed out of stock on 2026-10-27, and the median price is going up. This suggests tight MI300X supply.

### Gaps
- I did not confirm DigitalOcean 1x MI300X stock, or whether a new account needs a quota or limit increase before it can create GPU Droplets. Check this by trying it in the console or with `doctl`.
- Hot Aisle sign-up friction (KYC or credit card only) is not stated on its pricing page.
- No live check of Vast.ai search for AMD. The newest source is from March 2026.
- Shadeform's live catalog needs a login. Its public pricing URL returned 404.
- Spheron's availability claim is self-reported, by a competitor, and dated 2026-09-17.

## RunPod: what is the dated status of MI300X, and can the $25 credit be used on AMD hardware?

### Takeaway
RunPod has not removed the MI300X. It is still listed, but only on Secure Cloud. As of late Oct 2026 it is out of stock, and RunPod's public pricing page no longer shows any AMD GPU. Community Cloud has no MI300X: the API's $0.50 Community "price" is a placeholder. The console probably hides the GPU because it has no stock. I found no RunPod announcement or changelog entry about AMD. The $25 credit can be used on MI300X only if Secure Cloud stock comes back.

### Cited Findings
- **Pricing page (fetched 2026-10-27):** no AMD GPU (MI300X/MI325X/MI350X/MI355X) appears in the Pods, Serverless, Clusters or Reserved Clusters tables. Pods are billed per second ("Per-second rates for on-demand Pods...") — [RunPod pricing](https://www.runpod.io/pricing)
- **Docs GPU types (fetched 2026-10-27; page undated):** still lists `gpuTypeId` "AMD Instinct MI300X OAM", display name MI300X, 192 GB. The page has no Secure or Community flags, and there is no AMD entry in the Serverless GPU pools table — [RunPod GPU types](https://docs.runpod.io/references/gpu-types)
- **API flags:** RunPod's `gpuTypes` API returns a price for both clouds even when a GPU isn't offered in one of them.
  - For MI300X it returns `communityCloud: false` with a placeholder `communityPrice: 0.5`.
  - After the tracker's fix, "MI300X appears only on Secure Cloud".
  - The tracker had recorded the phantom $0.50 Community rows every day since 2026-09-29. The PR was merged 2026-10-25.
  - Source: [ewyluda/gpu-price-index PR #16](https://github.com/ewyluda/gpu-price-index/pull/16)
- **Stock:**
  - 2026-10-27 07:15 UTC: 1x MI300X Secure Cloud on-demand at $2.39, **Out of stock**. 8x MI300X is shown as "Reserved, custom (on request)" — [getdeploying MI300X](https://getdeploying.com/gpus/amd-mi300x)
  - 2026-09-17: the RunPod console listed MI300X at $2.39/hr but showed it as **Unavailable** — [Spheron pricing blog](https://www.spheron.network/blog/amd-mi300x-mi355x-pricing-2026/)
  - RunPod does not list MI355X (2026-08-21, STALE) — [Spheron pricing blog](https://www.spheron.network/blog/amd-mi300x-mi355x-pricing-2026/)
- **Price trackers:**
  - computeprices.com, updated 2026-10-27: RunPod MI300X at $2.39/hr on Secure Cloud, 1x. No Community price and no stock status — [computeprices RunPod](https://computeprices.com/providers/runpod)
  - A separate search snippet from the same site said "$1.99/hr" for the cheapest MI300X, and another snapshot said RunPod $2.19. Both are undated and conflict with $2.39, so treat them as stale.
- **Older context:** a koboldcpp issue from about 2025 reports that RunPod would not allow the koboldcpp template on an MI300X instance. This was a template problem, not an availability problem (STALE) — [koboldcpp #1319](https://github.com/LostRuins/koboldcpp/issues/1319)
- **No primary statement:** I found no RunPod changelog, blog, Reddit or X post about removing or restricting AMD GPUs. The Reddit search returned nothing relevant.

### Inferences
- Of the possible explanations, the evidence best fits "Secure Cloud only, and out of stock." There is no sign of a formal removal.
  - The GPU type is still in the docs and the API.
  - Trackers still pull a Secure Cloud price.
  - The 8x offer is reserved through sales.
  - It is missing from the pricing page and the deploy UI, probably because there is no stock.
- The user can check this in their own account without spending credits. The GraphQL fields below come from RunPod's known API schema; I did not verify them live. Query `https://api.runpod.io/graphql` with:
  ```
  query { gpuTypes(input:{id:"AMD Instinct MI300X OAM"}) { id secureCloud communityCloud securePrice lowestPrice(input:{gpuCount:1}) { stockStatus uninterruptablePrice } } }
  ```
- A pod-create request (`podFindAndDeployOnDemand` or `runpodctl create pod --gpuType "AMD Instinct MI300X OAM" --secureCloud`) will probably fail with "no instances available" while stock is zero. Requesting through the API does not get around a lack of stock.
- The $25 credit is not enough for an 8x reserved cluster, so the only way to use it on AMD is to catch 1x Secure Cloud stock. At $2.39/hr, $25 buys about 10 GPU-hours. A script that polls `stockStatus` and creates the pod when stock appears is the only scripted path.

### Gaps
- No live, authenticated RunPod API response from this session; it needs an API key. The live `stockStatus` and `secureCloud` values for MI300X were not seen directly. The flag values above come from the tracker PR (2026-10-25).
- No official RunPod statement on the AMD roadmap, the reason for the stock-out, or whether MI300X will return to on-demand.
- No Discord, Reddit or X user reports from Sep–Oct 2026 were found.
