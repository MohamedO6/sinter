# Hyperscaler and AMD-program access to AMD Instinct GPUs (MI300X, MI325X, MI355X), as of 2026-10-27

Research date: 2026-10-27. "Seen" dates are the dates on the source page or the data date that the source states. Several WebFetch calls to amd.com timed out. AMD facts come from search snippets of amd.com pages and from a dated first-hand write-up.

## What is the fastest, cheapest legitimate path to a few hours on one AMD Instinct GPU, including free credits?

### Takeaway
Use a single MI300X droplet (`gpu-mi300x1-192gb`) on AMD Developer Cloud. First claim the $100 AMD AI Developer Program credit. It is approved in about 3 business days and buys about 50 hours at $1.99/GPU-hr. If you cannot wait, pay as you go on a plain DigitalOcean 1x MI300X droplet at $2.59/GPU-hr, with no approval needed. Azure, OCI, and IBM rent MI300X/MI355X only as 8-GPU VMs or bare metal ($48–$69/hr per node), and Azure needs a quota request, so they are wrong for this job. AWS and Google Cloud offer no AMD Instinct instances.

### Cited Findings
**DigitalOcean GPU Droplets (commercial, self-serve)**
- MI300X: 1 or 8 GPUs, $2.59/GPU-hr on demand, $1.91/GPU-hr with a 12-month reservation. MI325X: 1 or 8 GPUs, $3.80/GPU-hr on demand, $2.88/GPU-hr reserved. MI350X: reserved $4.76, spot $2.46/GPU-hr. MI355X: spot only, $2.97/GPU-hr. The page says "New pricing is effective as of August 1, 2026". It lists no approval step for on-demand. Spot droplets can be reclaimed with about 2 h notice, or with less or none. Seen 2026-10-27. — [DigitalOcean GPU Droplet pricing](https://www.digitalocean.com/pricing/gpu-droplets)
- The MI350X and MI355X pages do not say how many GPUs each droplet has. The spot links point to 8-GPU configurations, so 1x is probably not available for MI355X. This is my inference from the URLs only. — [DigitalOcean GPU Droplet pricing](https://www.digitalocean.com/pricing/gpu-droplets)
- Conflict: Spheron (data dated 2026-08-21) lists DigitalOcean MI355X spot at $4.50/GPU-hr and says DigitalOcean's docs showed $11.19, which it calls "a likely copy error". The live pricing page shows $2.97 spot on 2026-10-27. — [Spheron MI300X/MI355X pricing 2026](https://www.spheron.network/blog/amd-mi300x-mi355x-pricing-2026/)

**AMD Developer Cloud (AMD-branded, runs on DigitalOcean)**
- 1x MI300X 192 GB droplet at $1.99/GPU-hr. The $100 credit covers about 50 hours. From a first-hand account dated 2026-09-20. — [lilting.ch, "Claiming the $100 AMD Developer Cloud Credit"](https://lilting.ch/en/articles/amd-developer-cloud-credit-journey)
- Spheron also lists AMD Developer Cloud at $1.99/GPU-hr ("Sept 2026 deployment", from a dev.to source). — [Spheron MI300X/MI355X pricing 2026](https://www.spheron.network/blog/amd-mi300x-mi355x-pricing-2026/)
- Conflict, stale: DigitalOcean's AMD Developer Cloud pricing doc lists 1x MI300X at $2.59/hr and 8x at $20.72/hr, but shows "Last verified 3 Jun 2025". — [DO docs: AMD Developer Cloud pricing](https://docs.digitalocean.com/products/amd/details/pricing/)
- Sizes are `gpu-mi300x1-192gb` (1 GPU, 20 vCPU, 240 GiB RAM, 720 GB boot disk, 5,120 GiB scratch disk) and `gpu-mi300x8-1536gb` (8 GPUs, 160 vCPU). Last verified 2025-06-03, so possibly stale. — [DO docs: AMD Developer Cloud features](https://docs.digitalocean.com/products/amd/details/features/)
- The credit allows "up to eight AMD MI300X GPU Droplets or one 8x AMD MI300X GPU Droplet". Droplets cannot be resized. Multi-node needs a support request. Only MI300X is mentioned. Last verified 2026-07-13. — [DO docs: AMD Developer Cloud limits](https://docs.digitalocean.com/products/amd/details/limits)
- Images: a "Vanilla ROCm" image, and "Quick Start Package" images with Docker containers for vLLM, SGLang, PyTorch, Megatron, and JAX. You enter the container with `docker exec -it rocm bash`. Jupyter starts automatically. Source is a 2025 AMD guide (may be stale). — [AMD: How to Get Started on the AMD Developer Cloud (2025)](https://www.amd.com/en/developer/resources/technical-articles/2025/how-to-get-started-on-the-amd-developer-cloud-.html)
- The DigitalOcean Marketplace has a "vLLM (ROCm7)" 1-Click image. — [DO Marketplace: vLLM (ROCm7)](https://docs.digitalocean.com/products/marketplace/catalog/vllm-rocm7/)
- A tutorial recommends region ATL1 and 1x MI300X. A droplet provisions in 2–4 minutes and requires an SSH key. — [lablab.ai tutorial](https://lablab.ai/ai-tutorials/amd-developer-cloud-host-llm-vllm)
- An AMD 2026 article describes running vLLM "for free" on AMD Developer Cloud. — [AMD: OpenClaw with vLLM on AMD Developer Cloud (2026)](https://www.amd.com/en/developer/resources/technical-articles/2026/openclaw-with-vllm-running-for-free-on-amd-developer-cloud-.html)

**Azure ND MI300X v5**
- Only size: `Standard_ND96isr_MI300X_v5`, 8 GPUs. No 1-GPU size. On demand $48–$96/hr per VM ($6.00–$12.00/GPU-hr). East US 2 and West US 3 are cheapest. Spot is about $8.87–$17.74/VM-hr (about $1.11–$2.22/GPU-hr). No published reserved price. Data as of 2026-07-15. — [Spheron Azure MI300X pricing 2026](https://www.spheron.network/blog/azure-mi300x-pricing-2026/)
- Sparecores lists $48/hr on demand in East US 2 and West US 3, $57.60/hr in Canada Central and North Central US, and spot from $8.87/hr. — [Sparecores ND96isr MI300X v5](https://sparecores.com/server/azure/Standard_ND96isr_MI300X_v5)
- Quota: an ND-series quota request "typically" takes 1–4 weeks. This is an unsourced claim from a vendor blog. — [Spheron Azure MI300X pricing 2026](https://www.spheron.network/blog/azure-mi300x-pricing-2026/)
- Azure does not offer MI355X (Spheron, data 2026-08-21). — [Spheron MI300X/MI355X pricing 2026](https://www.spheron.network/blog/amd-mi300x-mi355x-pricing-2026/)

**Oracle OCI**
- BM.GPU.MI300X.8: bare metal, 8 GPUs, $6.00/GPU-hr ($48/hr per node), data 2026-08-16. — [Spheron MI300X/MI355X pricing 2026](https://www.spheron.network/blog/amd-mi300x-mi355x-pricing-2026/)
- BM.GPU.MI355X.8: 8x MI355X, 2.3 TB HBM3e, 128-core 5th Gen EPYC, 3 TB DDR5, listed at "$8.60 per hour". The Oracle blog (fetch returned 403, so this comes from a search snippet) does not say whether the price is per GPU or per node. — [Oracle blog: GA of OCI AMD MI355X](https://blogs.oracle.com/cloud-infrastructure/post/announcing-general-availability-of-oci-amd-mi355x)
- Getdeploying and Spheron read $8.60 as per GPU ($68.80/hr per 8x node, Spheron data 2026-08-21). — [getdeploying MI355X](https://getdeploying.com/gpus/amd-mi355x); [Spheron](https://www.spheron.network/blog/amd-mi300x-mi355x-pricing-2026/)

**AWS, Google Cloud, IBM**
- AWS has no MI300X offering (comparison dated March 2026). AMD's 2026 AWS content covers EPYC CPU instances only. — [deploybase.ai Nvidia vs AMD GPU cloud 2026](https://deploybase.ai/articles/nvidia-vs-amd-gpu-cloud-2026-price-and-performance); [AMD blog: AMD on AWS (2026)](https://www.amd.com/en/blogs/2026/from-silicon-to-cloud-amd-on-aws-essentials.html)
- Google Cloud has no MI300X (same March 2026 comparison). One low-quality blog claims otherwise. — [deploybase.ai](https://deploybase.ai/articles/nvidia-vs-amd-gpu-cloud-2026-price-and-performance)
- IBM Cloud has an 8-GPU MI300X instance (1,792 GB RAM) with no public price found. — [IBM AMD Instinct MI300X on IBM Cloud](https://www.ibm.com/sa-ar/products/gpu-ai-accelerator/amd)

**Neocloud reference points (outside scope, but useful for comparison; data 2026-08-16 unless noted)**
- MI300X 1x/2x/4x VMs: Hot Aisle $2.99/GPU-hr. Spheron $3.59/GPU-hr for 1x/2x, data 2026-10-26. Vultr $1.85/GPU-hr preemptible. Runpod $2.39/GPU-hr, but "Unavailable" on 2026-09-17. — [Spheron MI300X/MI355X pricing 2026](https://www.spheron.network/blog/amd-mi300x-mi355x-pricing-2026/)

### Inferences
- A 27B model in BF16 needs about 54 GB for weights. That fits on one MI300X (192 GB) with plenty of room for KV cache, so a 1x droplet is enough.
- Cheapest path: about $0 for a few hours with the AMD credit, after a wait of about 3 business days. Fastest path: DigitalOcean 1x MI300X at $2.59/hr with no approval step, so a few hours cost under $15.
- An AMD Developer Cloud account is separate from a normal DigitalOcean account. Credits "can't be used on existing DigitalOcean accounts", so an existing DigitalOcean account does not shorten the credit path.
- Automation: AMD Developer Cloud and DigitalOcean droplets are standard DigitalOcean droplets, so the DigitalOcean API and `doctl` should work with the size slugs above. I did not verify this for AMD Developer Cloud teams; see Gaps.
- Hyperscaler minimum cost for one session is one 8-GPU node: about $48/hr (Azure or OCI MI300X) or $68.80/hr (OCI MI355X), plus quota or sales friction. That is 18–26x the cost of a 1x droplet.
- To test MI325X on one GPU, use DigitalOcean commercial at $3.80/hr. For MI355X on one GPU, I found no hyperscaler option and no AMD-program option.

### Gaps
- I could not confirm whether AMD Developer Cloud offers MI325X or MI355X droplets now. The page title of amd.com/developercloud mentions "MI325X Accelerators", but the fetch timed out, and DigitalOcean's AMD docs mention only MI300X.
- I could not reconcile the AMD Developer Cloud price: $1.99 (first-hand, Sep 2026) vs $2.59 (DigitalOcean doc, verified June 2025).
- I did not verify `doctl`/API support for AMD Developer Cloud accounts.
- I could not confirm from Microsoft or Oracle official pages the Azure quota process for new accounts, free-trial exclusion, or approval times, or OCI service-limit requirements. The OCI price comes from secondary sources.
- I found no published IBM price.

## What does AMD Developer Cloud offer now, and how long does access take?

### Takeaway
AMD AI Developer Program members can request a one-time $100 credit, about 50 MI300X GPU-hours at $1.99. Approval takes up to 3 business days. The credit expires about 30 days after deposit. You need a credit card, and the account must be a new AMD Developer Cloud account. Sign-up has known UI pitfalls but works.

### Cited Findings
- AMD says AI Developer Program members get "a complimentary $100 in AMD Developer Cloud credits". An older AMD cloud-access page describes about 25 hours (about $50) for first-time requests. — [AMD Developer Cloud page](https://amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html) (search snippet; the fetch timed out); [AMD Cloud Evaluation Programs](https://www.amd.com/en/developer/resources/cloud-access.html)
- Expiry conflict: one AMD page says 10 days after deposit, while the program terms and another AMD page say 30 days. In the first-hand case, credit granted about 2026-09-18 expired on 2026-10-19, which is about 30 days. — [AMD claim guide 2026](https://amd.com/en/developer/resources/technical-articles/2026/how-to-claim-amd-cloud-credits.html) (search snippet); [lilting.ch](https://lilting.ch/en/articles/amd-developer-cloud-credit-journey)
- Approval takes "within 3 business days". The credit is granted at AMD's sole discretion, based on your use case. It is meant for "independent developers and open-source project contributors". If denied, you can pay as you go or reapply. Contact: devcloudrequests@amd.com. — [AMD claim guide 2026](https://amd.com/en/developer/resources/technical-articles/2026/how-to-claim-amd-cloud-credits.html) (search snippet)
- Claim steps (2026-09-20 account):
  1. Join the AI Developer Program. You must click "Join" twice: the first creates the AMD account, the second enrolls you.
  2. Complete your profile.
  3. Go to My Benefits, choose "Free Cloud Credit", and submit the form.
  4. Activate the account from the welcome email.
  5. Sign in at devcloud.amd.com with AMD sign-in. The welcome-email link leads to a plain DigitalOcean login, which loops.
  6. Check the balance in the Credits tab. The Billing tab shows $0.00 even when the credit is active.
  — [lilting.ch](https://lilting.ch/en/articles/amd-developer-cloud-credit-journey)
- DigitalOcean's credit doc (verified 2026-10-01) has these rules:
  - You request credits through AMD emails or a banner on the GPU Droplet create page.
  - A valid payment method is required, and standard rates apply after the credit is used up.
  - Each account can use the credit once, and it is not transferable.
  - Credits cannot be used on existing DigitalOcean accounts.
  - Credits are for testing and development only, not production.
  — [DO docs: AMD Developer Cloud credits](https://docs.digitalocean.com/products/amd/details/credits/)
- AMD warns that if your card lapses while you hold credits, you can lose access to your GPUs and data. — [AMD claim guide 2026](https://amd.com/en/developer/resources/technical-articles/2026/how-to-claim-amd-cloud-credits.html) (search snippet)
- AMD also lists Vultr as a provider on its cloud-access page. Hackathons, such as the lablab.ai AMD events, give MI300X access through the Developer Program. — [AMD Cloud Evaluation Programs](https://www.amd.com/en/developer/resources/cloud-access.html); [lablab.ai: MI300X for AI hackathons](https://lablab.ai/ai-articles/from-zero-to-ai-builder-amd-developer-program)

### Inferences
- Plan for 1–3 business days, plus sign-up friction of about an hour, before the first GPU-hour on credit. If the benchmark must start today, pay as you go on the same platform or on DigitalOcean commercial.
- The credit is for testing and development, which fits a vLLM benchmark. Write a concrete use case (for example, "benchmarking vLLM serving of a 27B model on ROCm") in the request form, because AMD decides on use case.
- Start the run soon after the credit is approved: it expires about 30 days later, or possibly 10 days for some offers.

### Gaps
- The amd.com pages for the AI Developer Program, the Developer Cloud, and the 2026 claim guide timed out, so their exact current wording, credit amount, and expiry come from search snippets only.
- I found no 2026 Reddit or X reports of approval times or denial rates.
- I found no details of current university or startup grant programs for Instinct access, beyond the AI Developer Program and hackathons.
