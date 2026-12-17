# Prospective accelerator study (not yet run)

## Main question

Does shared-cap auditing reduce human labels needed to make correct simultaneous cap decisions on independent sources, while keeping false clearances below a predeclared rate? Evaluate a single primary contrast before adding detectors or targets.

## Compute and inputs

The current cloud has no visible GPU or TPU. A GPU run requires an authorized project, quota, and explicit budget, plus an agreed data-and-labeling plan. A single NVIDIA L4 (24 GB) is a practical starting point for sequentially serving two pinned 7B models with vLLM. TPU execution is a separate stack and is not a switch for the existing llama.cpp job. Start with a 100-source throughput/memory benchmark before scaling. Do not mix that benchmark into the test cohort.

- Two independent source domains and two pinned generator models; one fixed verifier per primary comparison.
- Plan around 750 independent source clusters per domain, up to four generations per model/source (roughly 12,000 candidate generations if all complete).
- Reserve disjoint development and test sources, and prevent near-duplicate passages across partitions. Prefer newly collected, consented or public permissively licensed sources.
- Use two blinded human raters and an adjudicator for sampled gold deliveries. Define acceptable answer, unsupported claim, ambiguous reference and abstention before starting. Track annotation time and agreement.

## Design

Freeze prompts, thresholds, candidate order protocol, nested cap rule and decisions before reading test labels. Compare direct independent capped audits with optimized development-only independent allocation and shared capped labels at matched unique-annotation budgets. Include a diagnostic with noisy unlabeled coverage and a no-transport target-population control. Evaluate answer delivery, risk among deliveries, false clearance and undecided rate separately, and report all prespecified cells. Exclude threshold selection on the test cohort.

Use paired source-level uncertainty for differences in delivery or correctness. For audit decision power, plan using source-disjoint development panels and clustered simulation; resampling overlapping panels does not create independent study replications. An exact one-sided direct test with error risk 15%, budget 20%, and alpha .025 needs about 466 delivered judgments for 80% power in a simple independent model; increase for clustering and incomplete coverage. Measure service latency separately in actual live requests, randomizing policy order and counting checker calls, model startup and timeouts transparently.

## Sources

- [Google G2 compute reference](https://docs.cloud.google.com/ai-hypercomputer/docs/evaluate-general-gpus)
- [Google Cloud accelerator-optimized pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized)
- [TPU inference documentation](https://docs.cloud.google.com/tpu/docs/tpu-inference)
- [vLLM serving documentation](https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html)

