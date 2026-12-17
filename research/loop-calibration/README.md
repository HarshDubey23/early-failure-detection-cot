# Calibrate the Loop, Not the Answer

[Original manuscript](../../paper2/main.pdf) · [Registration and amendments](../../results/live_hotpot/PREREGISTRATION.md) · [Experiment notebook](../../results/EXPERIMENTS_2026-11-28.md) · [Runtime errata](runtime-certification.md)

**Question.** Given labels from the policy's actual delivered outputs, how should the error rate of a generate–verify–retry loop be controlled? How much does a verifier buy if it is charged for its compute?

**Contribution.** Loop-level calibration tests error among deliveries of the policy, rather than transferring a bound on a first-answer policy to a new stopping rule. A separate model in the manuscript characterizes the decision to accept, retry or abstain using a history-dependent posterior risk threshold. The DP is a decision-theoretic result under its stated model, not a claim that a learned production policy is optimal.

**What the evidence supports.** The retained runs illustrate first-answer versus delivered-population miscalibration. The pre-specified two-thirds matched-FLOP criterion was met on the nine scale-up pairs (6/9) but not across all 14 pooled pairs (9/14). The compute metric is a FLOP proxy, not measured latency; the study does not establish that checkers always save or always cost compute. Several runs and analyses are exploratory; the primary record is the registration with its amendments.

**What exact means.** A risk can be calculated exactly for a defined finite population of stored candidate orders. That does not make a distribution over sampled/limited orders exhaustive over live inference. Some analyses use sampled orders, estimates or weighted replay. Do not generalize any zero-violation summary to all live traffic, versions, or search rules. The manuscript itself limits its theorem for data-dependent threshold search starts.

**Relation to the [previously released audit experiments](https://github.com/HarshDubey23/early-failure-detection-cot/tree/b56fbe82a57c06ff07f5c2d75f7e9c59af16d02d/research/retry-label-budget).** Calibration starts with labels of outputs selected by the target loop. The extension asks how much one can identify *before those labels exist*. When identification is inconclusive, the calibration paper supplies the natural next operation: label the target loop's deliveries and test the matching policy under a defined calibration design.
