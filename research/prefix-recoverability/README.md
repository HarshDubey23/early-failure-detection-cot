# Errors Are Not Choke Points

[Original manuscript](../../paper/main.pdf) · [ChokeBench](https://huggingface.co/datasets/Harsharhs/ChokeBench) · [Recovery methodology](../../docs/RECOVERY_SYSTEM.md)

**Object of study:** a failed trace from a specific generator and a prefix of that trace. Recoverability at a prefix is the chance of completing correctly by resampling from that prefix. It is not the same as an annotator's judgment that a particular step is wrong.

**Evidence:** the 230-trace ChokeBench comparison reports 73% localization of the annotated first error versus 45% localization of the measured choke point for the studied PRM. This is an exploratory localization comparison, not a claim about all verifiers. In the reported matched-compute comparison, even a free localization oracle gained 0.028 over restart at the stated budget. The paper does not establish universal optimality of restart.

**RAG companion limitation:** the original benchmark includes automatic-judge system comparisons. Agreement with humans was weak for the reported judge (κ = 0.219). There are no independent human ratings of comparative system outputs supporting a headline reduction.

**Correction to the original README's RAG interpretation:** under conditionally independent, identically distributed attempts and an invariant verifier, error conditional on delivery is cap-invariant *within a fixed source*. Averaging across sources can change the error rate: longer caps reweight sources according to their acceptance probabilities. The loop calibration paper studies the observed effect; the sharp-bound extension characterizes the underlying ambiguity. This correction does not alter the definition of prefix recoverability.
