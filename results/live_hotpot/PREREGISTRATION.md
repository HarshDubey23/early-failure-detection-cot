# Pre-registration: guaranteed retry loops on live HotpotQA answers

Written on 2026-11-27, before any generation for this experiment. Nothing below changes after data collection;
any deviation is reported as a deviation.

## Question
Do the strategies of stage 78 (math, PRM checker) carry over to a new domain (multi-hop RAG question answering),
new generators and a new checker? In particular, does conditioning the acceptance rule on free evidence about the
question's difficulty (agreement with earlier attempts) answer more questions at the same guarantee?

## Data
- 200 HotpotQA dev (distractor) questions, drawn with `random.Random(2026)`; file
  `data/external/hotpotqa/sample200.jsonl`. Per question: the 2 gold supporting paragraphs and the first 2
  distractor paragraphs, shuffled (same seed).
- Generators (Groq API, free tier): `allam-2-7b` and `openai/gpt-oss-20b` (`reasoning_effort: low`).
  Temperature 0.7, top_p 0.95, 4 independent samples per question per generator, max 120 output tokens
  (gpt-oss: 600, its reasoning counts against it).
- Prompt (fixed): the passages, the question, and the instruction to answer with only the short answer, or
  "Unable to answer" if the passages do not contain it.

## Labels and checker
- Correct: SQuAD-normalised gold answer contained in the normalised answer, or token F1 >= 0.6.
- Checker risk: LettuceDetect-base (`KRLabsOrg/lettucedect-base-modernbert-en-v1`), maximum sentence score of the
  answer against the passages and question. A refusal ("Unable to answer") gets risk 1 (all questions are
  answerable, so a refusal is never delivered as an answer).
- Agreement (label-free): normalised exact match of the answer with an earlier attempt's answer.

## Analysis (code: `scripts/78_strategy_tournament.py --samples ...`, unchanged otherwise)
- Chains of K = 4 attempts = a generator's 4 samples in a random order (5 orders per question).
- Strategies: single bar, CAR, agree (risk x 0.5 when agreeing), posterior (logistic model on risk, attempt,
  agreement count, best earlier risk, risk x agreement; cross-fitted), stop (posterior + early abstention at
  p < 0.05).
- 50 random halves of the questions; delta = 0.1; budgets eps in {0.1, 0.15, 0.2, 0.3}. Each generator is analysed
  separately and pooled (questions as units; a pooled chain belongs to one generator).

## Hypotheses
- H1. The single bar breaks its budget in more than 10% of splits for at least one generator at some eps.
- H2. CAR and posterior break their budget in at most 10% of splits at every eps (validity).
- H3 (primary). Pooled, at eps = 0.2: posterior answers more questions than CAR, 95% CI of the gain excluding 0.
- H4. Retry inflation: among checker-passed answers (risk < 0.5), the wrong share is higher on retries after a
  rejection than on first attempts (point estimate, with bootstrap CI reported).

## Honest limits stated in advance
200 questions is small; CIs will be wide. One checker family (LettuceDetect) is also the one that defines risk, but
correctness comes from gold answers, so evaluation is independent of the checker.

## Amendment 1 (2026-11-27, written before any data from the runs it adds)
- Two more generators on the same 200 questions, same prompt and settings: `qwen/qwen3.8-27b` (thinking removed
  from the answer) and `openai/gpt-oss-120b` (`reasoning_effort: low`, max 600 tokens).
- A second math generator, `microsoft/Phi-3.5-mini-instruct`, on MATH-500 with the same Kaggle PRM pipeline
  (8 samples, Math-Shepherd PRM), analysed with stage 78 unchanged. Hypotheses H2 and H3 apply to it as written.
- Sensitivity of stage 78 on the existing math data, reported whatever it shows: K in {3, 5}; agreement discount
  in {0.25, 0.5, 0.75}. These are robustness checks, not new hypotheses.
- Observed before writing this (from the first answers, not from any analysis): allam-2-7b answers in full
  sentences despite the instruction, so exact-match agreement will be rarer for it. The analysis is unchanged.

## Amendment 2 (2026-11-27, written before any data from the runs it adds)
Kaggle runs (2x T4 each), analysed with stage 78 unchanged; H2 and H3 apply to each as written.
- Math, more generators (8 samples per MATH-500 problem, Math-Shepherd PRM, same pipeline as the first run):
  `Qwen/Qwen2.5-Math-1.5B-Instruct` and `HuggingFaceTB/SmolLM2-1.7B-Instruct`.
- Math, a different checker type: `Qwen/Qwen2.5-1.5B-Instruct` samples (8 per problem, new generation) scored by an
  LLM judge, `Qwen/Qwen2.5-7B-Instruct`, risk = 1 - P("Yes") to "Is the final answer correct?" (Yes/No logprobs).
- RAG at scale: 1,000 HotpotQA dev (distractor) questions drawn with `random.Random(2027)`, same 4-passage
  construction and prompt as `scripts/79_live_hotpot.py`, 8 samples each (temperature 0.7, top_p 0.95,
  max 120 tokens), generators `Qwen/Qwen2.5-7B-Instruct` and `microsoft/Phi-3.5-mini-instruct`. Checker: the
  `lettucedetect` package with `KRLabsOrg/lettucedect-base-modernbert-en-v1`, risk = highest token hallucination
  probability in the answer (refusals: risk 1). Correctness and agreement as in the main protocol. K = 4 attempts
  drawn from the 8 samples, as in stage 78.

## Amendment 3 (2026-11-30, written before any data from the runs it adds)
Written while `harshitsaini1/cc-gsm8k-qwen15` and `harshitsaini1/cc-gsm8k-qwenmath15` are still running on Kaggle;
none of their outputs has been downloaded or looked at. The new run below has not been launched yet. It responds to
a review of the second paper: the certified-consistency rule (combo) was chosen after looking at the six earlier
runs, so on those runs it is exploratory; these runs test it.

### Runs (Kaggle, 2x T4, same pipeline as the two GSM8K kernels; code in `scripts/kaggle_cc/`)
- R1 (new): `Qwen/Qwen2.5-7B-Instruct` on MATH-500, 8 samples per problem (vLLM, temperature 0.7, top_p 0.95,
  max 1,024 new tokens, prompt "Please reason step by step, and put your final answer within \boxed{}"), graded
  against gold with `math-verify`. Checkers: Math-Shepherd PRM (weakest step, P(correct)) and a
  `Qwen/Qwen2.5-7B-Instruct` judge (P("Yes") to "Is the final answer correct?"). For R1 the judge is the generator
  itself (self-verification); this is stated, not hidden. Kernel slug `harshitsaini1/cc-math500-qwen7b`.
- R2, R3 (running): GSM8K test (1,319 problems), `Qwen/Qwen2.5-1.5B-Instruct` and `Qwen/Qwen2.5-Math-1.5B-Instruct`,
  same settings and checkers.
- Each (run, checker) pair is analysed separately: PRM (prm_min = prm) and judge (prm_min = judge).

### Analysis (stage 81 as revised before these outputs are downloaded; any later change is a deviation)
- Answers grouped by mathematical equivalence (`math-verify`), not raw strings; HotpotQA by SQuAD normalisation.
- Rules at k samples: `vote@k` (plurality, ties broken at random, no checker), `wvote@k` (checker-weighted vote:
  each sample weighs 1 - risk, deliver the heaviest answer, score = 1 - its weighted share), `check@k` (plurality
  with lower-risk tie-break, score = lowest checker risk among its samples), `combo@k` (cross-fitted logistic on
  vote share, that risk and distinct-answer share), `adaptive` (combo per k, per-k bars on disjoint folds).
  Learn-then-Test, fixed sequence over 49 thresholds, exact Clopper-Pearson, delta = 0.1, one sample order per
  calibration question.
- Validity, exact-population check: the run's questions (x 20 random sample orders each) are the population;
  200 calibration sets of n = half the questions are drawn i.i.d. with replacement; thresholds are set on each and
  the exact population risk and coverage at those thresholds are computed. Reported per rule: P(risk > eps).
- Coverage gains: mean over 200 two-level bootstrap replicates (resample the population of questions, then draw
  a calibration set from it, measure on that population), with the 2.5-97.5 percentile interval.
- **Primary cell, fixed now: eps = 0.2, k = 3** (three generator calls). Other cells are secondary.
- Cost: generator calls plus checker calls, a checker call priced at N_checker / N_generator generator calls
  (parameter ratio; both read the same solution tokens): 7.2 / 1.5 = 4.7 for the 1.5B generators, 7.2 / 7.6 = 0.95
  for R1. vote@k is also computed for k up to 8 to compare at equal total cost.

### Hypotheses
- H5 (primary). At the primary cell, combo@3 answers more questions than wvote@3 (interval excludes 0). We expect,
  from a reviewer's simulation on the first run, that it may not; either outcome is reported.
- H6. At the primary cell, wvote@3 answers more questions than vote@3 (interval excludes 0).
- H7. Under the exact-population check, every rule with mean coverage > 1% has P(risk > eps) <= 0.10 at every
  eps in {0.1, 0.15, 0.2, 0.3} and k in {2, 3, 4}.
- H8 (descriptive, no direction). At equal total cost (generator + checker), the coverage of vote@k' against
  combo@3 and wvote@3, k' = the largest k <= 8 within the same cost.
- H9. Retry inflation (H4) holds in R1-R3 with both checkers.
- H10. The per-question wrong-answer collision c(q) (unbiased, from each question's wrong-answer histogram)
  is lower on these math runs than on the HotpotQA runs (0.85-0.96 on the old metric).

## Amendment 4 (2026-11-30, same day, before any output of the runs it names was seen)
- Correction to amendment 3: the R1 configuration (`Qwen/Qwen2.5-7B-Instruct`, MATH-500, identical kernel code) was
  already running as `harshdubey123/cc-math-qwen7b` (launched 04:49 UTC by a co-author, before amendment 3 was
  written); none of its output has been seen. R1 is that kernel; no duplicate is launched. Everything else in
  amendment 3 applies to it unchanged.
- R4 (new, a second model family at 7B): `deepseek-ai/deepseek-math-7b-rl` on MATH-500, same kernel, settings,
  grading, checkers (PRM and the Qwen2.5-7B-Instruct judge; here the judge is not the generator) and analysis as
  R1. Checker ratio 7.2 / 6.9 = 1.0. Kernel `harshdubey123/cc-math500-dsmath7b`. H5-H10 apply to it as written.
