# Runtime certification: scope, erratum, and migration

## What was wrong

At the original commit, the API returned status `certified` with a confidence statement even where `certificate.covered` was false. The default live proxy asked for a caller-selected first model and decorrelated fallbacks; the JSON shipped with the app was built from uniformly ordered chains over stored RAGTruth responses. Choosing random order at runtime did not repair the different provider models, prompts, detector behavior, source distribution or labels. The legacy Gradio demo also displayed a pooled archive error rate on both complete and trimmed answers, although trimming is a separate policy.

## Current contract

A demo verifier pass can be delivered as `accepted_uncertified`; it is not a certified answer or a correctness label. `abstained` means the policy returned no answer. The legacy JSON field `certificate` is retained as a place to report scope and noncoverage. No live confidence level is asserted by the bundled profile. A certificate-required request must fail closed rather than silently downgrade. Numerical archives and thresholds are unchanged; retrospective calibration metrics remain research context only. Clients should migrate from checking `status == "certified"` to checking the exact terminal state and choosing whether to accept uncertified output.

## Requirements before enabling a real live certificate

1. Write down the estimand: error conditional on an answer being delivered by the **frozen** policy, on a specified source population. It is not a per-answer probability, a per-attempt guarantee or a calibration statistic.
2. Bind evidence to the generator IDs and revisions and settings; prompts; checker version and preprocessing; source population and time window; cap, order and acceptance threshold; refusal, trimming, timeout and abstention behavior. A model substitution, adaptation or scoring-rule change changes this contract.
3. Sample evaluation sources independently or use a design with explicit dependence and cluster handling. Measure labels on actual deliveries with independent human adjudication where an automatic label is not defensible, and report coverage/abstention separately. Keep threshold tuning separate or account for its search under the chosen error control method.
4. Fail closed when relevant scope is unverified or stale. A matching configuration is necessary but does not establish that future inputs follow the calibration population. Use drift monitoring to suspend coverage, not silently adapt under the old certificate.

No offline replay or stubbed API test replaces any of these requirements.

## Trace handling

Detailed verifier evidence belongs to the request and the particular attempt that produced it, not to the answer string. Identical answer text can be judged differently against different sources. The live response may include its own diagnostic text; the recent-traffic endpoint lists only operational metadata, not historical questions, model outputs, or sentence evidence. The demo is not an authenticated multi-tenant service. Do not expose it as one without access controls.
