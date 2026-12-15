---
title: CHOKE · Choke Points and Loop Risk Control
emoji: 🛡️
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: true
license: mit
short_description: Where LLM failures are decided; how to control loop risk
datasets:
  - Harsharhs/ChokeBench
models:
  - KRLabsOrg/lettucedect-base-modernbert-en-v1
  - lytang/MiniCheck-RoBERTa-Large
tags:
  - hallucination-detection
  - rag
  - llm-reliability
  - risk-control
  - conformal
---

# CHOKE: Choke Points and Risk Control in LLM Generate–Verify–Retry Loops

This is the project page for three papers and one benchmark, with a live system.

- **Paper I. Errors Are Not Choke Points.** The question is where a failed reasoning trace is actually decided.
  - [ChokeBench](https://huggingface.co/datasets/Harsharhs/ChokeBench) resamples four generators 64 times from every
    step of 469 failed ProcessBench traces.
  - A PRM finds 73% of human first errors but only 45% of choke points.
  - The human label is the choke point only about half the time.
  - Even an oracle gains just +0.028 over a plain restart.
- **Paper II. Calibrate the Loop, Not the Answer.** Retry loops accept harder questions on retries (*retry
  inflation*), so a threshold calibrated on first answers does not control the loop's risk.
- **Paper III. Auditing Language Models That Retry** (under review at CICTN 2027). Raising the retry cap changes
  which requests get answers. The paper gives the sharp interval for higher-cap risk from first-pass labels and
  coverage, and shows when first-pass labels can never decide.

Links: [Code on GitHub](https://github.com/HarshDubey23/early-failure-detection-cot) ·
[ChokeBench dataset](https://huggingface.co/datasets/Harsharhs/ChokeBench) ·
[XERJ Corpus](https://hub.xerj.org/corpus/harshdubey23--early-failure-detection-cot)

The Space renders these from the released data:

- an interactive ChokeBench trace explorer;
- localiser and gain-versus-restart charts;
- retry inflation;
- the RAGTruth table and identification bounds;
- an exact audit;
- the live CHOKE system below.

## The live system: CHOKE

**An inference-time reliability layer for retrieval-grounded LLM answers.** The demo runs one model and one prompt,
and both sides receive the same first answer.

- **Without CHOKE**, that answer ships unchecked.
- **With CHOKE**, every sentence is first checked against the source with LettuceDetect.
  - If any sentence is flagged, the answer is regenerated from scratch.
  - If no attempt passes, the answer is withheld.

Everything in the demo is live inference. No outputs are pre-recorded, no metrics are hard-coded, and no errors are
injected.

## What you can do in the Space

1. **Pick an example**, or paste your own question and document, or upload a `.txt`, `.md` or `.pdf` file. Press
   **Run both**.
2. **Compare the two answers.** Flagged sentences are underlined, and each attempt shows its rejection reason and risk
   score. A verdict states what the check cost in model calls, seconds and tokens.
3. **Click any sentence** to see which source sentences support it, scored by MiniCheck. MiniCheck is evidence for the
   reader. It is not the gate.
4. **Scroll to the evidence.** It is an exact replay of the archived RAGTruth study with human labels and no new
   generation. Below it are the transfer theorem and an exact binomial audit.

## Method

| Step | What happens |
|---|---|
| Generate | The generator answers from the document only. The default generator is `openai/gpt-oss-20b` through the Hugging Face router or Groq. |
| Verify | LettuceDetect (ModernBERT, trained on RAGTruth) gives each answer sentence a risk score. The answer passes only if every sentence scores below τ and the verifier covered the whole answer. |
| Restart | On a reject, the model regenerates from the same prompt, without feedback, up to the cap (3). If nothing passes, CHOKE abstains. |
| Never counted as success | Empty answers, refusals, truncated answers, incomplete verifier coverage and inference errors. |

## Results on the archive

The archive has 450 RAGTruth sources and 2,675 real answers from six generators, each with a human hallucination
label. All metrics are exact expectations over every retry order. The confidence intervals are 95% cluster bootstraps
over sources.

| Budget | τ | Cap | Hallucinated & shipped | Answered | Calls / question | Wrong → fixed | Right → lost |
|---|---|---|---|---|---|---|---|
| Baseline | — | 1, unchecked | 35.1% | 100% | 1.00 | — | — |
| 0.10 | 0.06 | 3 | 8.7% (7.1–10.4) | 73.9% | 1.91 | 38.3% | 2.0% |
| 0.15 | 0.36 | 3 | 12.6% (10.7–14.6) | 89.3% | 1.57 | 46.8% | 1.5% |
| **0.20 (default)** | **0.86** | **3** | **17.4% (15.6–19.5)** | **95.0%** | **1.38** | **41.8%** | **0.7%** |
| 0.30 | 0.98 | 3 | 25.3% (23.1–27.9) | 98.5% | 1.21 | 25.8% | 0.3% |

At the default setting the share of hallucinated answers that ship halves, from 35.1% to 17.4%, and 95% of questions
are still answered. The cost is 0.38 extra model calls per question.

## Theory behind it

When an answer is rejected, the retry lands on a different subpopulation of questions. A first-answer error rate
therefore does not determine the risk of the loop.

- **Transfer identity.** R_K = mix·R_1 + (1−mix)·L, with mix = C_1/C_K.
- **Nesting bounds.** The nesting-only identification interval is [C_1R_1/C_K, (C_1R_1 + C_K − C_1)/C_K].
- **Default setting.** Here the interval is 12.5%–36.1%. Adding the fixed-pool, uniform-order assumption narrows it to
  12.5%–28.2% (LP projection). The realised loop risk is 17.4%.
- **Consequence.** Calibrate and audit the loop's delivered answers. The audit in the Space is an exact one-sided
  binomial test with a Clopper–Pearson interval.

## Limits, stated plainly

- A pass means the verifier found no unsupported sentence. **It is not proof the answer is correct.** For example,
  derived arithmetic can be flagged even when it is right.
- τ was calibrated on six archived generators. **It does not transfer** to the generator in this Space, to live
  traffic, to a changed threshold or to an adaptive policy.
- At the default budget, the held-out violation rate (14%) exceeds δ = 10%. No confidence claim is made there.
- No result here is a safety certificate.

## Running it yourself

- **Space settings.** Add the secret `HF_TOKEN` (any token with Inference Providers access) or `GROQ_API_KEY`.
  Optionally set the variable `HF_MODEL`.
- **Privacy on the public Space.** Runs are kept in a temporary database that is cleared on restart, and visitors
  cannot list other visitors' runs.
- **Locally.** Run `start_choke.ps1` (Windows, with an offline Ollama option) or `docker compose up` to get full
  history, labelling, CSV/JSON export and live batches.
- **Code.** [github.com/HarshDubey23/early-failure-detection-cot](https://github.com/HarshDubey23/early-failure-detection-cot)

## Citation

```bibtex
@misc{choke2026,
  title  = {Calibrate the Loop, Not the Answer: A Diagnostic Study of Risk Control in Generate--Verify--Retry Loops},
  author = {Dubey, Harsh and Saini, Harshit and Jain, Prashant and Kumar, Himanshu and Kaushal, Gaurav and Chaudhary, Rohit},
  year   = {2026},
  note   = {KIET Group of Institutions. https://github.com/HarshDubey23/early-failure-detection-cot}
}
```
