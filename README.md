# inference-testing

Goal: a loop that lets a coding agent make an open-weight model run faster without changing what the model outputs. The first model is FLUX 3 Image Klein (FP8).

The spec is in Notion: [Spec: General-purpose inference optimization harness](https://app.notion.com/p/41d046be18798173b5d5eb69fe15106e).

## Compute

- Modal ($500 in credits): use for runs on one GPU. Runs on 8 GPUs use all the credits in a short time.
- AWS (large pool of credits): use for all work with 8 GPUs.

## Infrastructure

- Modal app `inference-testing`.
  - Secret `inference-testing-hf`: `HF_TOKEN`.
  - Secret `inference-testing-aws`: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`.
  - Volume `hf-cache`: keeps the weights between runs.
- S3 bucket for run outputs. `BENCH_S3_BUCKET` names it.
- Local keys are in `.env`, which git ignores.

## Where things live

- Bugs and future features: GitHub issues.
- Run results: S3.
- Notes and specs: Notion.
