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

## Amendment 5 (2026-11-30, before any output of R1-R4 has been downloaded and before G2-G4 are launched)
Written in response to a second review. At the time of writing R1-R3 are running and R4 is queued on Kaggle;
none of their outputs has been seen. G2-G4 below have not been launched.

### Analysis additions (stage 81 revision committed with or after this amendment; all secondary)
H5-H10 are evaluated exactly as written in amendment 3, with the registered rules (in particular `wvote` scored by
1 - W_top / sum(W)). Added as secondary rules, reported alongside:
- `wvotek@k`: the same weighted vote scored by 1 - W_top / k (does not collapse when every weight is small).
- `vote_rt@k`: checker-free vote whose score is 1 - share + U / k with U ~ Uniform(0, 1) independent of everything
  (a randomised threshold inside each vote-share level; ordering of levels unchanged).
- Attempt-indexed rules on one sample per attempt (K = 4), all with disjoint calibration folds as in Prop. 4:
  `single` (one bar on first attempts, used at every attempt), `car` (one LTT threshold per attempt on the raw
  checker risk, folds D_1..D_K, delta / K each), `vc` (value-conditioned: logistic on [risk, k, earlier agreeing
  answers capped at 2, best earlier risk, risk x agreement] fitted on half of the calibration questions, per-attempt
  thresholds on K disjoint folds of the other half). The earlier same-data versions are computed as ablations.
  All are evaluated with the exact-population check of amendment 3.
- math-verify comparisons: timeout raised from 5 s to 30 s; timeouts are counted and reported (they count as
  "not equal").
- Cost, secondary: FLOPs per call = 2 N (prompt + completion tokens) for the generator and 2 N (checker input
  tokens) for a checker, with token counts from the samples; plus the break-even checker cost ratio (the cheapest
  checker cost, in generator calls, at which vote_rt at equal cost matches the checker rule).

### Added hypotheses
- H11. At the primary cell (eps 0.2, k 3), wvotek@3 answers more than vote_rt@3 (two-level bootstrap interval
  excludes 0), on R1-R4 and G2-G4 with every checker.
- H12. Under the exact-population check at eps = 0.2, K = 4, `single` has P(risk > eps) > 0.10 and `car` and `vc`
  have P(risk > eps) <= 0.10, on every PRM-checked MATH-500 run.
- H13 (cost, G2/G3). With the 1.5B Skywork PRM as checker, the best checker rule at k <= 4 answers more than
  vote_rt at equal FLOPs cost (interval excludes 0). We do not predict a direction; either outcome is reported.
- H14 (G3). With 32 samples, vote_rt@k' at k' = 16 and 32 is compared with the best checker rule at equal FLOPs
  cost; a checker-free confidence baseline (mean token log-prob of one sample, LTT-thresholded) is compared with
  check@1. Descriptive.

### New runs (code `scripts/kaggle_cc/cc2-*/`; 2x T4, vLLM, temperature 0.7, top_p 0.95, prompt as amendment 3)
Checkers in all: `Qwen/Qwen2.5-Math-PRM-7B` (qprm, weakest step, P(correct)) and
`Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B` (sky, weakest step reward). Each (run, checker) analysed separately.
- G2 `harshdubey123/cc2-rescore-math500`: re-score the existing MATH-500 samples of Qwen2.5-1.5B and Phi-3.5-mini
  (8 per problem; uploaded as the private Kaggle dataset `harshdubey123/cc-rescore-samples`) with both checkers.
- G3 `harshitsaini1/cc2-math500-qwen15-n32`, `harshitsaini1/cc2-math500-qwen7b-n32`: 32 samples per MATH-500
  problem from Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct (max 1,024 new tokens), with prompt/completion token
  counts and token log-probs saved. Stage 81 is run with KV = 32 (vote up to 32) and the K = 4 checker rules.
- G4 `harshdubey123/cc2-olympiad-qwen7b`: OlympiadBench OE_TO_maths_en_COMP (674 text-only English competition
  problems, gold = the listed final answers), Qwen2.5-7B-Instruct, 8 samples, max 2,048 new tokens.
H5-H7, H9-H12 apply to G2-G4 as to R1-R4; H13 to G2/G3; H14 to G3.
Kaggle allows two concurrent GPU sessions per account; runs are launched as slots free up, in the order G2, G3
(1.5B), G4, G3 (7B), and the lab notebook records which were launched.

## Amendment 6 (2026-11-30, after a 5-replicate exploratory pass of the amendment-5 code on the old runs, before any output of R1-R4 or G2-G4 has been seen)
The exploratory pass on the main run showed that disjoint folds per attempt leave too few calibration questions per
fold (CAR answers 0.21 and the value-conditioned rule 0.00 at eps = 0.2, against 0.51 for the invalid single bar).
Added, before any confirmatory data: **loop-level calibration**. One bar is applied at every attempt, and it is
chosen by Learn-then-Test on the loop's *delivered* answers (per calibration question: delivered or not, and if
delivered whether the first accepted answer is wrong; one Bernoulli per question, so Prop. 3 applies exactly):
`loop` on the raw checker risk, `vc_loop` on the value-conditioned posterior (fitted on the other half).
- H15. At eps = 0.2, K = 4, `loop` and `vc_loop` have P(risk > eps) <= 0.10 under the exact-population check on every
  run, and `loop` answers more than `car` (interval excludes 0). Both are compared with vote_rt at matched
  generator calls and at matched cost (descriptive).

## Amendment 7 (2026-11-30, round 3 of review; G2-G4 are all still queued on Kaggle and no output of them exists)
Written before any G2-G4 output exists (status checked 2026-11-30: all four kernels `QUEUED`). R1-R4 and the five
earlier runs have been analysed; for every comparison below they are **exploratory**. G2-G4 are the confirmatory set.

### New baseline: checker-free risk-controlled adaptive consistency (`ac_loop`)
Sample one solution at a time from the same random order as the checker rules. From k = 2 on, stop when the
randomised vote score of amendment 5 (1 - plurality share + U / k) is below a bar tau, and deliver the plurality
answer (random tie-break); after Kmax samples without stopping, abstain. One bar for all k, chosen by Learn-then-Test
on the loop's delivered answers (one Bernoulli per calibration question, exactly as `loop`, Prop. 3). No checker.
`ac_loop@Kmax` is computed for every Kmax = 2..KV (KV = 8, or 32 on G3).

### Quach et al. (conformal language modeling) baseline (`clm`), descriptive
Sample up to K = 4; a sample enters the output set if its checker quality (P(correct)) is >= lambda_q and its answer is
not equivalent to one already in the set; stop when the set's best quality is >= lambda_s, or at K. Loss = no correct
answer in the set. lambda_q, lambda_s on a 10 x 10 grid {0, 0.1, ..., 0.9}; every configuration tested with a
Clopper-Pearson bound on the miss rate (all calibration questions) at delta / 100 (Bonferroni); among valid
configurations the one with the smallest mean set size on calibration is used. Reported: P(miss > eps), mean set
size, share of singleton sets, mean calls. Its guarantee (set coverage, no abstention) differs from ours (risk of a
single delivered answer), so no hypothesis compares coverage.

### Estimands and intervals (stage 85)
Thresholds on a finer grid: tau in {0.005, 0.010, ..., 0.995} (199 values), MIN_PASS 20, delta 0.1. Calibration on
half the questions (i.i.d. draw), exact risk on the population of NC = 20 orders per question, as before.
- Validity: 500 calibration draws; reported P(risk > eps), P(risk > eps + 0.02), mean, 90th percentile and maximum of
  the delivered risk.
- Coverage gains: the expected paired gain E[cov_A - cov_B] over calibration draws (both rules calibrated on the same
  draw). 95% interval: 200 bootstrap resamples of the questions (outer), each averaging the paired difference over 20
  calibration draws (inner); percentile interval. The spread of single-draw differences is reported separately.
- Matched generator calls: `ac_loop@Kmax` with the smallest Kmax whose mean generator calls are >= those of
  `vc_loop` (KV if none). Matched FLOPs: the smallest Kmax whose mean calls are >= the mean FLOPs cost of `vc_loop`
  in generator-call units, calls x (1 + rho), with rho the stage-82 FLOPs ratio of that (generator, checker) pair
  (KV if none). Both choices give the checker-free loop at least as much compute as `vc_loop`.

### Hypotheses (confirmatory on every (run, checker) pair of G2-G4; eps = 0.2, K = 4)
- H16. `vc_loop` answers more than `ac_loop` at matched generator calls (95% interval of the expected gain > 0).
- H17. `vc_loop` answers more than `ac_loop` at matched FLOPs (95% interval of the expected gain > 0).
- H18. `ac_loop` at both matched budgets has P(risk > eps) <= 0.10.
- Decision rule: the paper claims that a checker beats checker-free adaptive consistency only if H17 passes on at
  least two thirds of the confirmatory pairs; otherwise it states that checker-free adaptive consistency is at least
  as good at equal FLOPs on these runs. Pairs whose generator accuracy exceeds 0.85 are reported but flagged as
  saturated. A run whose kernel fails is reported as missing, not replaced.

### Disclosure found while writing this amendment
R4's stored solution texts are byte-level-encoded (vLLM returned raw byte-level tokens for deepseek-math: spaces as
`Ġ`, newlines as `Ċ`; 3,990 of 4,000 samples). Its answers were extracted from the encoded text and its PRM scored the
encoded text (no step breaks). Labels are regraded on CPU after decoding (stage 85 note); the R4 PRM scores cannot be
repaired without a GPU, so R4 checker results are reported as compromised.

## Amendment 8 (2026-11-30, round 4 of review; written and committed before any G2-G4 output was downloaded or seen)
Status at the time of writing (checked 2026-11-30 at the start of this round): G2 (`cc2-rescore-math500`) and G3
1.5B (`cc2-math500-qwen15-n32`) report `COMPLETE` on Kaggle, G3 7B and G4 report `RUNNING`. No output file of any of
them has been downloaded, listed or opened; they are downloaded only after this amendment is committed.

### Why
The round-4 review found that the randomised vote score of amendments 5 and 7 (1 - share + U / k) makes the
fixed-sequence Learn-then-Test search start at about 20 accepted questions that are a random subsample of the
unanimous ones; one or two wrong answers in that small set push the Clopper-Pearson bound over eps and the search
stops at a tiny bar (R1, AC@2: median bar 0.05). The randomised checker-free baselines were therefore far weaker than
the deterministic score allows, and the "checker beats adaptive consistency by 20-55 points" result of round 3 was an
artefact of that choice. The deterministic score is valid under Prop. 3 (any fixed score; ties only coarsen the
grid). This amendment replaces it everywhere a checker-free baseline is compared with a checker rule.

### Changes (stage 85, stage 81)
- `ac_loop` (amendment 7) now uses the deterministic score 1 - share (plurality share among the first k samples,
  ties for the plurality answer broken by the stored random key, as `vote`). Everything else is unchanged (one bar for
  all k >= 2, LTT on delivered answers, Kmax = 2..KV). The randomised version is kept as an ablation `ac_rt@Kmax`
  (Kmax <= 8). H16-H18 are evaluated with the deterministic `ac_loop`; nothing else in them changes.
- Stage 81: every comparison that used `vote_rt` as the checker-free comparator (H11, H13, H14 and the break-even
  checker cost) now uses the deterministic `vote` (score 1 - share). `vote_rt` remains in the tables as an ablation.
- Frontiers (stage 85, descriptive): `loop` and `vc_loop` are also computed with attempt budgets K' in {2, 3, 4, 6, 8}
  (sequential features computed for KV attempts; the value-conditioned logistic refitted for each K'), next to
  `ac_loop@Kmax` for every Kmax. Reported: answered share against mean generator calls and against mean FLOPs cost
  (calls x (1 + rho) for checker rules), at eps = 0.2. H16/H17 keep `vc_loop` at K = 4 as registered.
- Break-even checker cost (stage 85, descriptive): rho* = c_AC(cov_vc) / calls_vc - 1, where cov_vc and calls_vc are
  `vc_loop`'s mean coverage and calls and c_AC(c) is the smallest mean call count at which the AC frontier
  (linear interpolation between adjacent Kmax, achievable by randomising Kmax) reaches coverage c. The checker is
  worth its cost only if its cost per call, in generator calls, is below rho*. rho* < 0 means adaptive consistency
  reaches the same coverage with fewer generator calls even if the checker were free. Matched generator calls is the
  latency-optimistic comparison for the checker (its prefill assumed free); matched FLOPs is the FLOPs comparison.
- CLM (amendment 7) stays descriptive and is removed from the headline: its registered loss (no correct answer in the
  set, unconditionally) is not the selective risk the other rules control. Specialised to selective delivery (one
  delivered answer, risk conditional on delivery, one bar) it is the `loop` rule, which is reported.

### Not changed
eps, delta, grid, MIN_PASS, NC, N_VAL, bootstrap sizes, the matched-budget rules, the decision rule of amendment 7,
the saturation flag, and the treatment of failed kernels. R1-R4 and the five earlier runs stay exploratory; their
numbers in the paper are recomputed with this amendment and the earlier (randomised) numbers are reported as
superseded.

## Amendment 9 (2026-11-30, round 5 of review; written and committed before any checker score of G2-G4 exists locally and before any G2-G4 file is analysed)
Status at the time of writing (checked 19:46Z): `harshdubey123/cc2-rescore-olympiad-qwen7b` (G4 checkers),
`harshdubey123/cc2-rescore-math500` (G2 v2), `harshitsaini1/cc2-rescore-qwen15-n32` (G3 1.5B checkers) and
`harshitsaini1/cc2-math500-qwen7b-n32` (G3 7B generation) are all `RUNNING`; no output of any of them has been
downloaded. The generation-only outputs of G3 1.5B and G4 (round 4, checker passes crashed) are on disk; in round 4
they were opened only to confirm they were well formed (row counts, fields present, log-probs saved). No accuracy,
agreement, log-prob, label or any other statistic of any G2-G4 file has been computed or recorded, and none is
computed before this amendment is committed. Code: `scripts/87_hybrid.py`, committed with this amendment (developed
and tried on R1, R2 and the main Qwen-1.5B run only, which stay exploratory).

### Why
Round-5 review: (W1) the checker-free comparator was under-tuned: VC-loop's posterior is learned (logistic, fitted on
one calibration half, one LTT bar on the other) while AC used a fixed score 1 - share; a learned checker-free loop with
the same protocol closes most of the gap (reviewer's script, R1 PRM: .886 at 3.04 calls vs VC-loop .848 at 3.6 FLOPs-
calls). (W2) Matching "the smallest Kmax with calls >= the checker rule's budget" lets the checker-free loop underspend
when its frontier saturates (all of KV used is still below the checker's FLOPs), which favours the checker at matched
FLOPs. (W3) rho* is knife-edge and was reported without intervals. (W4) "AC" was not Aggarwal et al.'s adaptive
consistency (Beta stopping statistic). (W5) H16-H18 must be tested on G2-G4.

### Changes (stage 87; stages 81, 84, 85 unchanged and still run as registered)
(a) Registered checker-free comparator for H16-H18: `lac@Kmax`, a learned checker-free loop with VC-loop's protocol
exactly: logistic P(plurality wrong | share, k, distinct answers / k, (top count - second count) / k), fitted on half
A of the calibration questions (5 orders each, k = 2..Kmax), one bar chosen by fixed-sequence LTT on the loop's
delivered answers on half B (one order each). Kmax in {2..8} (KV = 8) or {2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32}
(G3, KV = 32). The deterministic `ac` of amendment 8 is kept for continuity; stage 85's H16-H18 (amendment 7/8 form)
are still computed and reported.
(b) Matching. For a rule X with budget b_X (mean generator calls, or FLOPs in generator-call units = calls + rho x
checker calls actually made) and a comparator family Y with frontier F_Y (points (budget, coverage) of its Kmax
variants plus (0, 0), coverage made monotone, linear interpolation = randomising between adjacent variants), the
comparison is made at b = min(b_X, largest budget on F_Y), with X's own coverage read off X's frontier at b (VC-loop:
K' in {2, 3, 4, 6, 8}; hybrid: K in {2, 3, 4, 6, 8}). Gain = F_X(b) - F_Y(b). An interpolated point is a randomised
mixture of two certified policies; its delivered risk is <= eps whenever both are, so it holds at 2 delta (union
bound), not delta; this is stated wherever an interpolated point is used.
(c) Log-prob baseline `lp@Kmax` on runs whose samples carry token log-probs (G3, G4): score 1 - exp(mean token
log-prob) of the current sample, deliver it when below one bar, loop-level LTT (Prop. 3), k from 1 (the only
checker-free rule that can stop after one sample). Compared with `lac` at matched calls (descriptive; this also
answers H14's log-prob part).
(d) Break-even checker cost rho*_X = (c_lac(cov_X) - calls_X) / checks_X (c_lac: fewest mean generator calls at which
the lac frontier reaches X's coverage). If the frontier never reaches cov_X within KV samples, rho* is reported as
censored at the sample cap (+inf), not as a number. Interval: question bootstrap (outer) x calibration draws
(inner, means), percentile 95% interval, with the share of censored resamples.
(e) Hybrid policy `hyb@K` (derived from the optimal-stopping result, Thm. 1 of the paper, in its single-bar form):
at attempt k, deliver the plurality if the learned free posterior q_k (lac's logistic, fitted for k = 1..K) is
below the bar; otherwise call the checker on the new sample and deliver it if VC-loop's posterior v_k is below the
same bar; otherwise continue; abstain after K. Fits on half A, one bar by fixed-sequence LTT on the hybrid's
delivered answers on half B. Cost = calls + rho x checks actually made. Primary: K = 4; frontier K in {2, 3, 4, 6,
8}. Exploratory only: `dp@4,mu`, the plug-in solution of Thm. 1's programme on a discretised state (20 x 10 posterior
bins), lambda family certified by fixed-sequence LTT (on R1 it is worse than VC-loop; reported, not tuned).
(f) `aac@Kmax`: Aggarwal et al.'s adaptive consistency, stopping statistic P(p_second >= p_top) under
Beta(n_top + 1, n_second + 1), as a score with one LTT bar (risk-controlled), plus their fixed bar 0.05 (`aac95`,
no risk control, reported). The deterministic loop of amendment 8 is renamed "share loop" in the paper.
(g) Replicates (compute): 300 validity draws; intervals 150 outer x 8 inner. eps = 0.2, delta = 0.1, grid, MIN_PASS
as before. rho for G2-G4 from the kernels' token counts (checker `<c>_tokens`; generator prompt + completion tokens
where saved, else stage 82's counts for the same generations) with N = 7.62e9 (Qwen2.5-Math-PRM-7B) and 1.54e9
(Skywork PRM 1.5B).

### Hypotheses (confirmatory on every (run, checker) pair of G2-G4 that has checker scores; eps 0.2)
- H16'. VC-loop (K = 4) answers more than `lac` at matched generator calls (matching (b); 95% interval > 0).
- H17'. The same at matched FLOPs.
- H18'. Every `lac@Kmax` has P(risk > eps) <= 0.10 over the validity draws.
- H19. `hyb@4` answers more than `lac` at matched FLOPs, and more than VC-loop (K = 4) at matched FLOPs (both
  intervals > 0). H20: every `hyb@K` has P(risk > eps) <= 0.10.
- Decision rules: as amendment 7 for H17' (two thirds of pairs, saturated pairs flagged). The hybrid becomes the
  paper's method only if H19 passes on at least two thirds of the confirmatory pairs; otherwise the paper reports it
  as a negative or mixed result. Missing kernels are reported as missing.

### Erratum to amendment 9 (2026-12-01, found while revising the paper, before any G2-G4 checker score was analysed)
Amendment 9 states that no accuracy or other statistic of any G2-G4 file had been computed or recorded. That is
wrong: the round-4 paper (commit a17ce67) already reported, without a checker, G3 1.5B accuracy 0.524 (pass@32 0.866)
and G4 accuracy 0.399 (pass@8 0.619), computed from the generation-only outputs. No agreement, log-prob, checker or
comparison statistic had been computed. The amendment's rules were not changed in the light of these two numbers, but
the statement was false and is corrected here.

### Correction to the erratum (2026-12-01, round 6)
The erratum's heading says it was written "before any G2-G4 checker score was analysed". That is also wrong: it was
committed at 2026-12-01T01:50:39Z (625c4b6), after the G4 checker scores had been downloaded (2026-11-30T20:42Z) and
stages 85 and 87 had been run on G4 (logs of 2026-11-30 20:49Z and 20:54Z). The erratum changes no rule and corrects
only a statement about what had been computed before amendment 9 (committed 2026-11-30T19:59:08Z, before any G2-G4
checker score existed locally), so the confirmatory analysis is unaffected; the heading's timing claim is withdrawn.

## Amendment 10 (2026-12-01, round 6; scale-up, written and committed before any of its kernels is launched)
Status at the time of writing (02:30Z): none of the runs below has been launched or has produced any output. The
Skywork re-scoring of G2-G4 (kernels re-pushed at 02:16Z with the memory fix, see the lab notebook) is running and no
Skywork score from it has been seen. Amendments 7-9 and the G2-G4 analysis are unchanged by this amendment.

### Why
G2-G4 test whether a checker pays at matched FLOPs on MATH-500 / OlympiadBench with Qwen and Phi generators and a
math PRM. The scale-up asks the same question (i) with an exact, nearly free checker (unit tests) in a second domain
and (ii) with larger or different-family generators on MATH-500, so that the conclusion does not rest on one model
family and one kind of checker. These runs report in a later version of the paper.

### Runs (code `scripts/kaggle_cc/cc3-*/`, the amendment-5 template; 2x T4, vLLM, temperature 0.7, top_p 0.95, seed 0)
- S1 `harshitsaini1/cc3-code-qwencoder7b`: `Qwen/Qwen2.5-Coder-7B-Instruct`, 16 programs per task on HumanEval+
  (163 tasks: the 164 EvalPlus tasks minus HumanEval/32, whose plus test fails the canonical solution outside the
  EvalPlus harness; found while testing the harness on canonical solutions, before any generation) and MBPP+ (378
  tasks), max 1,024 new tokens. Prompt: HumanEval prompt in a code block / MBPP text plus its first base test, then
  "Write the complete function in one ```python code block." The last code block is the program.
  - Label (`correct`): every EvalPlus plus test passes (run in a subprocess, 120 s limit).
  - Exact checker `ut`: the original base tests pass (HumanEval `check`, MBPP `test_list`; 20 s limit); P(correct)
    = 1 or 0. Cost rho = 0 (CPU execution, no accelerator FLOPs); its wall time is reported, not priced.
  - Answer class (for voting and every checker-free rule): hash of the program's outputs (repr, or exception type) on
    all plus inputs, without the expected outputs. Equivalent classes therefore share the label.
  - HumanEval+ and MBPP+ are analysed as one run of 541 tasks (S1) and, descriptively, separately.
- S2 `harshdubey123/cc3-math500-qwen14b-awq`: `Qwen/Qwen2.5-14B-Instruct-AWQ`, MATH-500, 16 samples, max 1,024 new
  tokens, token log-probs saved.
- S3 `harshitsaini1/cc3-math500-llama8b`: Llama-3.1-8B-Instruct, loaded from `unsloth/Llama-3.1-8B-Instruct` (an
  ungated copy of the same weights; the meta-llama repository is gated and the kernels hold no Hugging Face token).
  Otherwise as S2.
- S4 `harshdubey123/cc3-math500-mistral7b`: `mistralai/Mistral-7B-Instruct-v0.3`, otherwise as S2.
- Checkers on every run: `Qwen/Qwen2.5-Math-PRM-7B` (qprm) and `Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B` (sky,
  value head only, one sample at a time; same scores as the official forward pass without the full-vocabulary
  logits), each P(correct) at the weakest step. On S1 both PRMs are out of domain and are reported as such.
Order of launch (two GPU sessions per account): S1 and S3 on harshitsaini1, S2 and S4 on harshdubey123, each as soon
as that account's Skywork re-scoring kernels finish. The lab notebook records launch and download times.

### Analysis (stages 81, 85, 87 as committed at this amendment; KV = 16)
Pairs: (S1, ut), (S1, qprm), (S1, sky), (S2-S4, qprm), (S2-S4, sky): 9 pairs. rho per pair from the kernels' token
counts as amendment 9 (g) (rho = 0 for ut). Code runs use exact answer-class equality (`--domain qa`; the class is a
hex hash, unchanged by normalisation). `lac` Kmax in {2..8, 10, 12, 16}; VC-loop K' in {2, 3, 4, 6, 8}; hybrid K in
{2, 3, 4, 6, 8}; replicates, eps (0.2), delta (0.1), grid, MIN_PASS, matching rule (b), break-even (d) and the
log-prob baseline (c) exactly as amendment 9. Stage 81 (H5-H7, H11, H12 as amendment 5) with KV = 16.

### Hypotheses (confirmatory on each pair above that has scores; eps 0.2)
H16', H17', H18', H19, H20 exactly as amendment 9. Decision rules as amendment 9, applied (1) to these 9 pairs and
(2) to these pairs pooled with G2-G4's. Additionally, H21 (S1): with the exact checker, VC-loop answers more than
`lac` at matched FLOPs (rho = 0); we expect it to, so that a pass shows the comparison can favour a checker. Pairs
with accuracy > 0.85 are flagged as saturated. A kernel that fails, or a checker pass that crashes, is reported as
missing, not replaced; one relaunch after a fix that does not touch the analysis is allowed and recorded.
