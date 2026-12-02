# Pre-registered experiments, results as of 2026-11-28

Protocol: `results/live_hotpot/PREREGISTRATION.md` (main text + amendments 1 and 2, all written before the data
they cover). Analysis: `scripts/78_strategy_tournament.py` (50 question-halves, delta = 0.1, K = 4); retry inflation
(H4) at checker risk < 0.5. Raw samples: `data/external/exp_runs/` (gitignored; Kaggle outputs).

## Runs

| run | generator | domain | checker | accuracy | checker AUROC | status |
|---|---|---|---|---|---|---|
| math-1 | Qwen2.5-1.5B-Instruct | MATH-500 x 8 | Math-Shepherd PRM | 0.529 | 0.837 | analysed (stage 78 main) |
| math-2 | Qwen2.5-Math-1.5B-Instruct | MATH-500 x 8 | Math-Shepherd PRM | 0.721 | 0.772 | analysed |
| math-3 | SmolLM2-1.7B-Instruct | MATH-500 x 8 | Math-Shepherd PRM | 0.193 | 0.870 | analysed; too weak to certify anything at 15-20% |
| math-4 | Phi-3.5-mini-instruct | MATH-500 x 8 | Math-Shepherd PRM | 0.457 | 0.818 | analysed |
| judge | Qwen2.5-1.5B-Instruct | MATH-500 x 8 | Qwen2.5-7B judge P(yes) | 0.529 | 0.922 | analysed (fixed rerun; the first run was invalid: surface forms of "Yes"/"No" overwrote each other, AUROC 0.177) |
| rag-1 | Qwen2.5-7B-Instruct | HotpotQA 1,000 x 8 | LettuceDetect (token max) | 0.511 | 0.861 | analysed |
| rag-2 | Phi-3.5-mini-instruct | HotpotQA 1,000 x 8 | LettuceDetect (token max) | 0.726 | 0.551 | analysed |
| live | allam-2-7b, gpt-oss-20b/120b, qwen3.8-27b | HotpotQA 200 x 4 | LettuceDetect | | | Groq collection incomplete (daily limits) |

## Hypotheses

**H4, retry inflation (wrong share among checker passes, first attempt vs retry after a rejection):** holds in every run.

| run | first attempt | retry |
|---|---|---|
| math-1 (stage 75) | 0.313 [0.284, 0.340] | 0.594 [0.550, 0.634] |
| math-2 | 0.203 [0.170, 0.234] | 0.469 [0.399, 0.539] |
| math-3 | 0.448 [0.389, 0.509] | 0.638 [0.585, 0.694] |
| math-4 | 0.306 (n = 1,228) | 0.566 (n = 615) |
| judge | 0.240 (n = 1,629) | 0.618 (n = 511) |
| rag-1 | 0.202 [0.175, 0.229] | 0.347 [0.267, 0.432] |
| rag-2 | 0.261 [0.236, 0.287] | 0.394 [0.276, 0.516] |

**H1, a single bar breaks its budget in > 10% of splits:** math yes (math-1: 38-76% across eps; math-2: 36-56%);
math-4: 12% at eps 0.2, 62% at 0.3. HotpotQA no (the single bar is either infeasible or valid there).

**H2, validity of CAR and posterior (<= 10% of splits):** posterior holds in every run and budget. CAR fails once
(math-2, eps = 0.2: 12%).

**H3 (primary), posterior answers more than CAR at eps = 0.2:**
- math-1: +14.5 [+13.0, +16.1]; math-2: +14.7 [+11.5, +17.8] (and +20.6 [+15.5, +25.8] at eps = 0.15). Holds.
- judge (LLM-judge checker): +44.6 [+40.5, +47.9] (47.8% answered vs CAR's 3.2%); +43.1 at eps 0.15; -3.5 [-4.7, -2.5] at eps 0.3; single bar breaks in 28% (eps 0.2) and 88% (eps 0.3) of splits. Holds at 0.15 and 0.2.
- math-4: +22.8 [+18.4, +27.1] (29.0% answered vs CAR's 6.2%); +12.6 [+8.9, +16.5] at eps 0.15. Holds.
- math-3: no coverage for any method at 15-20% (generator too weak). Not informative.
- HotpotQA (rag-1, rag-2, pooled): nothing is certifiable at eps <= 0.2 by any method (among answers with risk
  < 0.02 the wrong rate is already 20-26%). At eps = 0.3: rag-1 -5.2 [-10.2, -1.4], rag-2 +3.5 [-11.2, +18.4].
  **H3 fails for HotpotQA.**

## Why it fails on HotpotQA: a prediction of the theory, checked

Agreement among resamples is evidence of correctness only if wrong answers rarely repeat (collision rate c small)
while correct ones do. Measured share of answers that repeat another sample's answer for the same question:

| run | wrong answers (c) | correct answers | posterior gain at eps 0.2 |
|---|---|---|---|
| math-1 | 0.29 | 0.97 | +14.5 |
| math-2 | 0.49 | 0.99 | +14.7 |
| math-3 | 0.23 | 0.80 | (no coverage) |
| math-4 | 0.33 | 0.96 | +22.8 |
| rag-1 | 0.96 | 0.98 | not certifiable (eps 0.3: -5.2) |
| rag-2 | 0.85 | 0.91 | not certifiable (eps 0.3: +3.5, n.s.) |

On multi-hop RAG the model repeats the same wrong entity across samples (a misreading of the passages is a
property of the question, not of the sample), so agreement carries no information, exactly as the collision
condition predicts. In math, wrong derivations scatter and agreement separates correct from wrong.

## What this supports and what it does not
- Supported: retry inflation in 5 runs, 2 domains, 2 checker families; validity of attempt-indexed risk control;
  value-conditioned acceptance gains of ~15-21 points of coverage on math with 2 generators; a falsifiable
  condition (low wrong-answer collision) that predicts where the gain appears and where it does not.
- Not supported: any gain from agreement on multi-hop RAG; certification of short HotpotQA answers at <= 20% with
  LettuceDetect (its scores separate wrong short answers poorly: AUROC 0.55 for Phi-3.5).
- Pending: the live Groq runs (3 of 4 models stopped at the free tier's daily limit).

## 2026-11-30: stage 81 pooled over all six runs (certified consistency)

All six stage-81 runs are complete (40 rule x eps rows each); hotpot_phi35 has no stage-81 run.
Pooled over the 72 (run, eps, k) cells, combo@k vs vote@k at matched calls: combo answers more in 41,
fewer in 15, tie 16 (both ~0 coverage, mostly SmolLM2 and HotpotQA at eps <= 0.15); mean gain +5.2 points,
median +4.1. Biggest gains: Qwen-1.5B PRM eps 0.15 k=3 (57.3% vs 39.6%), Qwen-Math-1.5B eps 0.1 k=2 (44.6% vs 15.4%).
Losses: Phi-3.5 k=3/4 at eps 0.1-0.2, HotpotQA Qwen-7B eps 0.3 (by 1-3 points).

Validity (share of 50 splits where the held-out-half risk exceeds eps, cells with coverage > 1%):
vote mean 0.018 (2 of 51 cells > 0.1), combo 0.050 (5 of 58, max 0.18), adaptive 0.020 (0 of 18),
check-alone 0.083 (15 of 48, max 0.34).

Caveat on the metric: the held-out half is finite, so its empirical risk is noisy and the rate overstates
P(true risk > eps). Stage 81 now also reports the rate with the risk measured on all questions at the chosen
thresholds (all-data proxy; it includes the calibration half, so it is optimistic in the other direction).
On the main run (prm_samples.jsonl, the only raw file in the repo) the numbers reproduce exactly and every
rule is <= 0.10 on the all-data rate (combo max 0.08, check@3 0.10). The other five runs need the Kaggle
outputs to recompute; until then their check-alone cells above 0.1 (up to 0.34 on Qwen-Math-1.5B) stay
unexplained and check-alone must not be presented as valid.

Verdict: combo@k (vote share + checker risk + distinct share) is the method to lead with. It beats risk-
controlled majority voting at matched compute on 4 of 5 math runs with signal; its validity slips (<= 0.18 on the
noisy metric) are of the size test-half noise produces (P(>= 9 of 50 | p = 0.1) = 0.06 for one cell; 58 cells tested).
The checker alone is not trustworthy. Adaptive early stopping is valid but does not beat vote@3.

## 2026-11-30 (later): response to review — weighted vote, equivalence grouping, exact-population validity

Pre-registration first: amendments 3 and 4 in `results/live_hotpot/PREREGISTRATION.md` (committed and pushed
before any new kernel was launched and before the GSM8K outputs were downloaded). Primary cell fixed: eps 0.2, k 3.

### Kaggle runs
| slug | config | status at writing |
|---|---|---|
| harshitsaini1/cc-gsm8k-qwen15 | GSM8K, Qwen2.5-1.5B, PRM + judge (R2) | running (not downloaded) |
| harshitsaini1/cc-gsm8k-qwenmath15 | GSM8K, Qwen2.5-Math-1.5B, PRM + judge (R3) | running |
| harshdubey123/cc-math-qwen7b | MATH-500, Qwen2.5-7B, PRM + self-judge (R1) | running (launched 04:49 by a co-author, before amendment 3; identical config, adopted as R1 in amendment 4) |
| harshdubey123/cc-math500-dsmath7b | MATH-500, deepseek-math-7b-rl, PRM + Qwen-7B judge (R4) | queued (pushed by me; expected 3-5 h) |
`kernels push` on harshitsaini1 was refused by Kaggle ("Maximum batch GPU session count of 2 reached"), not by the
proxy. Kernel code: `scripts/kaggle_cc/`.

### Stage 81 rewritten (`scripts/81_certified_consistency.py`)
- Answers grouped by `math-verify` equivalence (+ light string normalisation); HotpotQA by SQuAD normalisation.
  Main run: questions whose correct samples were split across string variants 30/388 raw -> 0/388; Phi-3.5 29 -> 1.
  Groups that mix correct and wrong labels (grader inconsistency): 2 (main), 0 (Phi-3.5).
- New rules: `vote@k` checker-free with random ties (k up to 8), `wvote@k` (weights 1 - risk, deliver heaviest,
  score 1 - weighted share), `combo2@k` ablation (no distinct share). Adaptive now uses disjoint folds per k.
- Validity: exact-population check (200 i.i.d. calibration draws of n = Q/2 from the empirical population of
  questions x 20 sample orders; exact risk). Gains: 200 two-level bootstrap replicates.
- Cost: checker call priced at the parameter ratio (4.7 Qwen-1.5B/PRM, 4.9 judge, 1.9 Phi-3.5/PRM, ~0.02-0.04 LD).
- Rerun on the 5 runs with raw data: math_qwen15_prm, math_judge_qwen15, math_phi35, hotpot_qwen7b, hotpot_phi35.
  The math_qwenmath15 and math_smollm2 summaries are the old format (raw data not reachable) and are superseded.
- Note: the judge run's samples are identical to the main run's (same answers and correctness; only the checker differs).

### Results at the primary cell (eps 0.2, k 3; answered share, exact population)
| run | vote@3 | wvote@3 | combo@3 | vote@8 | combo - wvote | wvote - vote |
|---|---|---|---|---|---|---|
| Qwen-1.5B / PRM | .530 | .627 | .594 | .656 | -.035 [-.23, +.08] | +.110 [-.01, +.25] |
| Qwen-1.5B / judge | .530 | .003 | .593 | .656 | +.593 [+.36, +.78] | -.510 [-.66, -.35] |
| Phi-3.5 / PRM | .343 | .461 | .421 | .521 | -.029 [-.35, +.10] | +.114 [.00, +.21] |
| HotpotQA Qwen-7B / LD | .174 | .050 | .104 | .293 | | |
| HotpotQA Phi-3.5 / LD | .000 | .000 | .010 | .030 | | |
Averages over 24 PRM cells (4 eps x k 2-4): combo - wvote -1.6 (combo behind in 18, ahead in 6); wvote - vote +7.1
(ahead 21, behind 0); combo - vote +5.5. combo - combo2 = 0.0 everywhere on math (distinct share adds nothing).
Judge checker: wvote collapses (judge P(yes) nearly binary; 44% of wrong answers < 0.01, 26% > 0.9); cause not isolated.
At equal total cost vote@8 (cost 8) beats every checker rule at k <= 3 on all three math runs and ties wvote@4
(cost 22.8) on the main run.
Validity (exact): max P(risk > eps) over cells with coverage > 1%: vote 0.095, wvote 0.10, check 0.085, combo 0.075,
adaptive 0.065; no cell above 0.10. The old check-alone violations (up to 0.34) do not reappear on these runs.
Collision c(q) (unbiased, wrong-answer histograms): 0.15 / 0.15 / 0.17 math, 0.92 / 0.71 HotpotQA.

Verdict, honestly: with a PRM, the checker-weighted vote is the best checker-using rule and our combo is
exploratory and not better; with an LLM judge combo is the only checker rule that works. Counting checker compute,
plain voting with more samples is at least as good. The paper is repositioned accordingly (headline +17.7 withdrawn).

### Citations
HF papers API: 2411.17501 = Stroebl, Kapoor, Narayanan, "Inference Scaling fLaws" (2024) — bib fixed.
2602.05370, 2610.23255, 2602.01637, 2509.23007: not found on HF (API or title search); arxiv.org unreachable;
removed from the paper with the claims that rested only on them. Verified and added: 2405.01563 (conformal
abstention), 2401.10480 (ESC), 2305.11860 (Adaptive-Consistency), 2208.02814 (CRC), 2407.21787 (Large Language
Monkeys), 2408.03314 (Snell et al.). Conformal Alignment (Gui, Jin, Ren, NeurIPS 2024) and Jin & Candes (JMLR 2023)
are not indexed on HF; cited by venue without an arXiv id.

### Theory
Prop. 2 split into Prop. 3 (fixed-k rules, one order per question, exact) and Prop. 4 (attempt-indexed, disjoint
folds, delta/(K-1) each); the paper now says the CAR/value-conditioned numbers come from the same-data version that no
proposition covers. Cor. "optimal acceptance" removed; Prop. 1 described as elementary; collision prop is a bound,
used descriptively.

### Open
H5-H10 await R1-R4; retry inflation (H9) for them needs stage 78/80 once downloaded. CAR and RAGTruth results still
from the same-data implementation (not rerun with folds).

## 2026-11-30 (round 2 of review): exact checks everywhere, loop-level calibration, R1-R4 analysed

### Code
- Stage 81: `wvotek` (score 1 - W_top / k), `vote_rt` (checker-free, 1 - share + U / k), loop rules on one sample per
  attempt: `single` (bar on first answers), `loop` (one bar, LTT on the loop's delivered answers; Prop. 3 exact),
  `car` / `vc` (per-attempt bars on K disjoint folds, Prop. 4), `vc_loop`, same-data ablations. math-verify timeout
  5 s -> 30 s, timeouts counted (10 / 10,060 on the Qwen-1.5B samples, 0 elsewhere). Break-even checker cost.
  `--kv` for >8 samples.
- Stage 82: FLOPs ratio from token counts (Qwen-1.5B/Shepherd 4.95, Qwen-1.5B/judge 5.02, Phi-3.5/Shepherd 2.01).
- Stage 74: RAGTruth exact-population check (200 i.i.d. draws of half the sources) + fold CAR.
- Stage 83: retry inflation on R1-R4 (H9). Stage 84: hypothesis table (`results/certified_consistency/hypotheses.md`).
- Amendments 5 (secondary rules, FLOPs, H11-H14, runs G2-G4) and 6 (loop-level, H15) committed before any R1-R4 output
  was downloaded. Amendment 6 was written after a 5-replicate exploratory pass on the old runs showed fold rules starve.

### Exploratory runs, exact population, eps 0.2
- Single bar P(risk > eps): main run .33/.54/.73 at eps .15/.2/.3 (paper v1 said 38/66/76 on the split metric);
  judge .39, Phi .28. Loop bar max P .09 over all runs and budgets; fold CAR valid but answers .109 (main) vs loop .433;
  VC-loop .593 (main), .592 (judge, where loop on raw risk certifies nothing), .440 (Phi).
- RAGTruth: answer-level bar breaks in 12.5-20% (LD) / 19.5-36.5% (MiniCheck) of draws at eps <= 0.2; chain-level
  (= loop) <= 0.5% and answers more than same-data CAR (LD .939 vs .892, MC .729 vs .628) and fold CAR (.733, .350).
- Voting, k = 3: wvotek - vote +9.3 / +5.9 / +12.7 points (all intervals include 0). Judge collapse was the
  total-weight normalisation: wvote-total .006, wvotek .569. vote_rt@3 vs vote@3 +2.7/+2.7/-2.4 (n.s.; reviewer's
  +5.4 not reproduced with U/k jitter); vote_rt@8 .694 vs vote@8 .646 (main). combo trails wvotek in 27/36 math cells.
- Cost: vote_rt@8 (cost 8) .694 vs wvotek@3 .617 (cost 17.9); break-even checker cost <= 0.67 generator calls.

### Pre-registered R1-R4 (all four kernels complete; R4's judge pass failed: prompt > 3,072-token context)
| run | H5 | H6 | H7 | H9 | H10 | H11 | H12 | H15 |
|---|---|---|---|---|---|---|---|---|
| R1 Qwen-7B MATH / PRM | fail | pass | pass (.07) | pass | pass | fail | pass | fail |
| R1 / judge (self) | fail | fail | fail (.11) | pass | pass | fail | pass | fail |
| R2 Qwen-1.5B GSM8K / PRM | fail | pass | fail (.13) | pass | pass | pass | pass | pass |
| R2 / judge | fail | pass | fail (.13) | pass | pass | pass | pass | fail |
| R3 Qwen-Math-1.5B GSM8K / PRM | fail | fail | pass (.10) | pass | pass | pass | fail | fail |
| R3 / judge | fail | fail | fail (.11) | pass | pass | fail | fail | pass |
| R4 deepseek-math-7b MATH / PRM | fail | fail | fail (.11) | pass | pass | fail | pass | fail |
H7 failures are 0.11-0.13 for check@k / wvote at eps <= 0.15 out of ~70 cells (MC s.e. ~0.02): consistent with
delta = 0.1 but failed as registered. H8: wvote@3 - vote at equal cost from -0.27 to +0.02, no interval excludes 0.
H15 fails mostly on "loop > CAR" (loop rules themselves valid everywhere, max P .09). R3 is saturated (86% accuracy).
Inflation (first -> retry): R1 PRM .21 -> .44, judge .13 -> .61; R2 .11 -> .29, .17 -> .41; R3 .07 -> .27, .09 -> .31;
R4 .39 -> .66.

### Kaggle
`kaggle datasets create` works through the wrapper: private dataset `harshdubey123/cc-rescore-samples` (the
Qwen-1.5B and Phi-3.5 MATH-500 samples). Launched 2026-11-30 after R1-R4 finished (all four queued at last check):
G2 `harshdubey123/cc2-rescore-math500`, G4 `harshdubey123/cc2-olympiad-qwen7b`, G3 `harshitsaini1/cc2-math500-qwen15-n32`,
`harshitsaini1/cc2-math500-qwen7b-n32`. Kernel code untested on GPU (Skywork PRM via its GitHub inference repo,
Qwen2.5-Math-PRM-7B via trust_remote_code). github.com and datasets-server.huggingface.co are blocked from this
container (not needed: the kernels fetch from Kaggle).

### Paper
Rewritten as a diagnostic paper ("Calibrate the loop, not the answer"): single bar breaks; loop-level calibration fixes
it; voting is the rule to beat at equal compute; combo is a negative result. Old Tables 1-2 (same-data CAR/VC, split
metric) and fig2_coverage removed. Open: G2-G4 (cheap-checker cost question, 32 samples, OlympiadBench), the shipped
app calibration is still same-data CAR.

## 2026-11-30 (round 3 of review): checker-free AC loop, CLM, exceedance, FLOPs for R1-R4, R4 repair

### Pre-registration
Amendment 7 committed (5bc7271) while all four G2-G4 kernels were `QUEUED` (no output exists): `ac_loop` (checker-free
adaptive consistency, loop-level LTT), `clm` (Quach et al.), finer grid (199), exceedance statistics, expected-gain
intervals (200 question resamples x 20 calibration draws), matched calls / matched FLOPs; H16 (VC-loop > AC at matched
calls), H17 (at matched FLOPs), H18 (AC valid); decision rule: claim a checker win only if H17 passes on >= 2/3 of the
G2-G4 pairs. R1-R4 and the old runs are exploratory for all of this.

### Found: R4 texts were byte-level encoded
vLLM returned deepseek-math-7b-rl's outputs as raw byte-level tokens (`Ġ` = space, `Ċ` = newline) in 3,990/4,000
samples. Stage 86 decodes, re-extracts and regrades: 72 labels change, accuracy 0.445 -> 0.461. The Math-Shepherd PRM
scored the encoded text (no newlines, so one "step"); cannot be redone on CPU. R4 checker results flagged as
compromised in the paper. Stages 81/83/85 now use the regraded file. R4 single bar P(viol) 0.20 -> 0.33; inflation
0.373 -> 0.645 (was 0.390 -> 0.662).

### FLOPs for R1-R4 (stage 82 extended; PRM input capped at the kernels' 2,048 tokens)
R1 PRM 1.00, R1 judge 1.01, R2 4.95 / 5.06, R3 4.92 / 5.06, R4 1.11 (decoded texts). The previous summaries used the
parameter ratios (0.95 / 1.0 / 4.7 / 4.95 / 1.04) under the name FLOPs. Stage 81 rerun on all seven R pairs with these:
R1 equal-cost vote moves from 5 to 6 samples (wvote@3 - vote@6 = -0.001 [-0.08, +0.09]); everything else unchanged
except R4 (regraded).

### Hypotheses, corrected scope
H12 was registered for PRM-checked MATH-500 runs only: R1 PRM and R4 PRM, both pass (2/2). Exploratory elsewhere:
pass R1 judge, R2 PRM, R2 judge; fail R3 x2. H7 now passes on R1 PRM (max 0.070) and R3 PRM; fails on 5/7 (0.11-0.13).

### Stage 85 (exploratory), eps 0.2
See results/loop_baselines/*/summary.md and paper Table 5. VC-loop minus AC loop at matched generator calls: +0.20 to
+0.55, all intervals > 0 (AC needs >= 2 samples; VC-loop stops at 1.3-3.5). At matched FLOPs: -0.036 (R2 judge, [-0.062, +0.001]) to +0.027, no
interval excludes 0; the AC loop at Kmax = 8 usually spends less compute than VC-loop (R1: 3.0 vs 3.6; Qwen-1.5B MATH:
4.7 vs 15.9). Raw-risk loop bar loses to AC at matched FLOPs on the three old MATH runs and R1 PRM. AC valid
everywhere (max P(viol) 0.10). CLM: at eps 0.2 on MATH-500 almost never certifies (unconditional miss rate, pass@4 0.84
on R1); on GSM8K sets of ~1 answer. Single-bar exceedance, R1 PRM: P(risk > eps) 0.66, P(risk > eps + .02) 0.34, mean
0.207, p90 0.240, max 0.267. Paired single-draw differences remain wide; expected-gain intervals are informative
(e.g. vc_loop - loop on R1 PRM +0.151 [+0.088, +0.215]).

### Theory
New Prop. (calibration size): (i) per-attempt bars with K folds: attempt k gets any bar with prob <= n r_k / (K m*),
m* = max(20, ceil(log(delta/K)/log(1-eps))); (ii) sufficient margin for the loop bar c / sqrt(n q); (iii) per attempt
c_K / sqrt(n q_k / K). Proved with Markov, Chernoff and Hoeffding (CP bound <= Hoeffding bound).

### Kaggle
All four G2-G4 kernels still `QUEUED` on both accounts (checked twice during the round). G2's input glob was made
mount-agnostic and fail-fast locally, but could not be pushed: both accounts at 2 sessions. If the queued G2 version
finds no input under /kaggle/input/cc-rescore-samples/, it will produce empty outputs; relaunch with the committed fix.

### Paper
Abstract/intro/limitations/conclusion rewritten around: single bar overshoots modestly but systematically; loop bar
valid; calibration-size proposition; checker wins per generator call, ties per FLOP (exploratory). R1 timing corrected
(launched before amendment 3; amendment 4 disclosed). §System states that the shipped calibration is same-data CAR.
Formal comparison with CLM added.

## 2026-11-30 (round 4 of review): deterministic AC score, frontiers, break-even cost, G2/G3 checker failure

### Pre-registration
Amendment 8 committed (c707e14) before any G2-G4 output was downloaded. At the start of the round G2 and G3 1.5B
reported COMPLETE, G3 7B and G4 RUNNING. Amendment 8: the checker-free baselines (ac_loop, and vote in place of
vote_rt in H11/H13/H14 and the stage-81 break-even) use the deterministic score 1 - share; frontiers over attempt
budgets; break-even checker cost rho*; CLM out of the headline.

### Why the round-3 headline was wrong
The randomised score 1 - share + U/k puts a random subsample of unanimous questions at the start of the
fixed-sequence search (~20 accepted); one or two wrong among them push the CP bound over eps and the search stops at
a tiny bar (R1 AC@2 median bar 0.05). Quick check on R1/PRM (stage 85 --quick): AC@2 .697 deterministic vs .461
randomised; AC@3 .815 at 2.30 calls. The "+20 to +55 points per generator call" was an artefact.

### G2 / G3 1.5B: both checkers failed on Kaggle
Downloaded after amendment 8. Generations are fine (G3 1.5B: 32 x 500 samples with token counts and log-probs), but
sky.jsonl / qprm.jsonl are empty: Skywork PRM_MODEL has no `.device` under the image's transformers, and
Qwen2.5-Math-PRM-7B's remote code reads `config.pad_token_id`, which the new transformers no longer defaults.
Fixed in the kernel template (device from parameters; pad_token_id set; transformers pinned to 4.45-4.49 for the
checker phase), G2 relaunched (version 2) and a `rescore_gen` kernel `harshitsaini1/cc2-rescore-qwen15-n32` launched on
G3 1.5B's generations (kernel source). G3 7B and G4 were already running with the broken checker code and will need
the same rescoring. Both relaunched kernels were QUEUED at launch.

### Timing record (amendment 8 vs G2-G4 downloads)
Amendment 8 commit c707e14 at 2026-11-30T18:56:36Z. Downloads (local file times): G2 output 18:58:55Z, G3 1.5B output
18:59:02Z, G4 output 19:09:03Z; all after the amendment. G2's old version had found its input (13 MB of
generations collected; the mount-agnostic, fail-loud glob was in it) and failed only in the checkers. G2 version 2
(input glob as before plus the checker fixes) was pushed at ~19:00Z and replaces the old version; G4 rescore pushed
~19:10Z; G3 1.5B rescore pushed ~19:00Z.

### H16-H18 on G2-G4: not testable this round
No checker score exists for any G2-G4 run (both checker passes crashed), and H16-H18 are defined on the value-
conditioned checker loop (H18's matched budgets are set by VC-loop's calls), so none of them can be evaluated yet.
They are recorded as untested, not as pass or fail; the rescoring kernels will provide the scores.

### Stage 85 rerun (amendment 8, eps 0.2 only; 500 validity draws, 200 x 20 bootstrap)
Only eps 0.2 was rerun (the paper uses only eps 0.2 from stage 85; other eps cells of the round-3 files are gone).
VC-loop minus AC (deterministic) at matched generator calls: Qwen-1.5B MATH PRM +0.008 [-0.05, +0.06], judge +0.020
[-0.01, +0.07], Phi +0.090 [-0.02, +0.24]; R1 PRM +0.153 [+0.12, +0.19], judge +0.160; R2 +0.251 / +0.215; R3 0;
R4 +0.186. At matched FLOPs: -0.02 to +0.08, intervals include 0 on 8/10; exceptions R2 PRM +0.053 [+0.03, +0.07]
and R4 +0.177 [+0.03, +0.30] (corrupted checker). Break-even rho*: 0.12 / 0.20 on the old Qwen-1.5B runs (FLOPs rho
~5); infinite on R1/R2/R4 because the deterministic AC loop saturates below VC-loop's coverage within 8 samples.
Deterministic AC is conservative (mean delivered risk 0.05-0.14 at eps 0.2); the randomised ablation beats it at
Kmax = 8 on R1 (.878 vs .844), R2 (.942 vs .891), R4 (.27 vs .13), and loses badly at small Kmax (R1 AC@2 .466 vs
.697). Neither score dominates. Exploratory H16 (stage 84): pass R1 x2, R2 x2, R4; H17: pass R2 PRM, R4; H18 all pass.
H11 vs deterministic vote: 2/7 (R2 x2).

### choke
Shipped calibration switched to the loop-level bar (risk.loop_threshold; stage 74 export; app/car.json). Held-out
RAGTruth halves at eps 0.2: 16.2% delivered wrong, 94.2% answered, 2/50 halves over budget (same-data CAR: 14.6%,
89.9%, 0/50). Stage 74's exact() step exceeds this container's memory, so the export now runs before it; results/car
csv/md files are unchanged.

### Theory
Prop. 5 reduced to its necessary part (i); the Hoeffding sufficient conditions and the "about K times more data"
claim are withdrawn (required margin ~0.29 > eps at our sizes; comparing sufficient conditions proves nothing).

### Kaggle at end of round
G2 v2 QUEUED, G3 1.5B rescore QUEUED, G3 7B generation RUNNING, G4 rescore RUNNING. Next round: download the rescores,
run stages 81/85 (G3 with --kv 32), then 84 with the G runs as confirmatory; launch cc2-rescore-qwen7b-n32 once G3 7B
finishes (its checker pass will crash like the others).

## 2026-11-30 (round 5 of review): equal tuning, optimal-stopping theorem, hybrid, choke fixes, G4 confirmatory

### Pre-registration and timing
Amendment 9 committed 9dc5fb5 at 2026-11-30T19:59:08Z, together with `scripts/87_hybrid.py` (developed and tried
only on R1, R2 and the main Qwen-1.5B run). At 19:46Z all four kernels were RUNNING and no G2-G4 checker score
existed locally. First G2-G4 download after the amendment: G4 rescore (`cc2-rescore-olympiad-qwen7b`) at
20:42:22Z. G3 7B generation reported COMPLETE at 20:42Z; its rescore kernel `harshitsaini1/cc2-rescore-qwen7b-n32`
pushed at 20:42:35Z. The Kaggle API rate-limited every status call between ~19:50Z and ~20:40Z.

### G4 rescore: Skywork crashed again (CUDA OOM), Qwen PRM complete
Skywork PRM 1.5B ran out of GPU memory on the long Olympiad solutions (`lm_logits.float()` over the full vocabulary,
16 of 5,392 rows scored); Qwen2.5-Math-PRM-7B scored all 5,392. Under the registered rule the G4/Skywork pair is
missing, not replaced. FLOPs ratio G4/qprm 0.992 (stage 82 `g`, kernel token counts).

### Stage 87 (amendment 9; exploratory on the ten old runs)
See results/hybrid/*/summary.md and paper Table hyb. The runs that predate the inverted-cdf quantile fix (R1/PRM,
R2/PRM, main) had rho* interval limits inside the censored mass printed as nan; they are set to inf post hoc (noted
in their summary.json). Hybrid: its design (one bar, free posterior first, check only when agreement is
inconclusive) was chosen after a quick R1 pass in which the plug-in DP (dp@4) was worse than VC-loop; both are
reported.

### choke
Exact CP bound (one random chain per source), certificate states delivered-answer risk, calibrated random order by
default (caller-chosen first model / decorrelated order flagged as not covered), adapt() sets the single bar. Stage
74 export rerun (CAR_SKIP_EXACT=1; the exact step still exceeds memory, its round-4 table is kept and labelled):
bars unchanged at eps 0.15/0.2/0.3, 0.04 -> 0.06 at 0.1; held-out halves at eps 0.2: 16.2% wrong, 93.5% answered,
7/50 halves over budget on the noisy test-half estimate (was 2/50).

### Round 5, continued (2026-12-01): remaining rescores
At 01:48Z G2 v2, G3 1.5B rescore and G3 7B rescore were COMPLETE; downloaded 01:48:26Z (amendment 9 committed
2026-11-30T19:59:08Z). In all three the Skywork pass crashed again after ~1.5 min (sky.jsonl 40-56 rows, same CUDA
OOM path as G4); Qwen2.5-Math-PRM-7B scored every sample. Confirmatory pairs available: G2 Qwen-1.5B, G2 Phi-3.5,
G3 Qwen-1.5B (n32), G3 Qwen-7B (n32), G4 Qwen-7B, all with the Qwen PRM (5 of the 10 registered pairs); the five
Skywork pairs are missing. G2's samples file mixes both generators; split by problem-id prefix before stages 85/87.
FLOPs ratios (stage 82 `g`): G2 Qwen 4.90, G2 Phi 1.94, G3 1.5B 4.90, G3 7B 0.99, G4 0.99. Stage 81 (H5-H12) was
not run on G2-G4 this round (compute); only H16-H20 are evaluated.

### Confirmatory results (Qwen PRM; results/certified_consistency/hypotheses_g.md)
G2 Qwen-1.5B: H16' +0.253 [+0.18, +0.39] pass; H17' -0.274 [-0.37, -0.16] fail (rho 4.90; matched at the free
loop's largest budget 4.75 calls); H18' pass. G2 Phi-3.5: H16' +0.316 pass; H17' +0.120 [+0.04, +0.21] pass (rho
1.94). G4: H16' +0.342 pass; H17' +0.168 [+0.07, +0.27] pass (rho 0.99). rho* censored (inf) on all three: the
learned free loop never reaches VC-loop's coverage within 8 samples. H19 fails on all three (hybrid - VC-loop at
matched FLOPs -0.025 / -0.041 / -0.027, intervals excluding 0); H20 holds. Original H16-H18 (share loop) hold on all
three. G4 log-prob loop certifies nothing at eps 0.2. G3 (both generators, KV 32): checker scores complete, stages
85/87 still running at the end of the round (32-sample class grouping and features are slow); reported as pending in
the paper, not as results. Decision rule of amendment 7: 2 of 3 analysed pairs pass H17', but 7 of 10 registered
pairs are missing or pending, so the rule is not applied.

### Exploratory stage 87 (ten runs)
VC-loop minus learned free loop at matched calls: positive on R1 x2, R2 x2, Qwen-1.5B judge; at matched FLOPs
negative (interval excluding 0) on six of eight unsaturated pairs, none positive. rho* 0.06-0.98 below rho (1.0-5.1)
everywhere; intervals exclude rho on R1/PRM and R2/judge only. Hybrid level with VC-loop on 7 of 8 unsaturated pairs,
behind on R2/PRM; DP worse than VC-loop on R1. Risk-controlled Aggarwal AC ties the learned free loop on 8 pairs and
beats it on Phi-3.5 and R4. VC-loop's P(risk > eps) reaches 0.110 on R2/judge at 300 draws (MC error ~0.018).

## 2026-12-01 (round 6): confirmatory G2-G4 completed, Skywork relaunched, stage 81 on G2-G4, amendment 10

### G3 (Qwen PRM, KV 32)
The round-5 background jobs for G3 (stages 87/85, started 01:48Z) were still alive at the start of this round and
were not duplicated; both finished (G3 1.5B ~02:47Z, G3 7B ~03:00Z). Results (results/certified_consistency/hypotheses_g.md):
G3 1.5B: H16' +0.307 [+0.22, +0.45] pass; H17' +0.089 [+0.02, +0.18] pass (rho 4.90; the free loop plateaus at 0.62
with 24 samples, VC-loop 0.71); H18' pass (0.077); H19 fail (hyb - VC -0.033); H20 pass. G3 7B (acc 0.73): H16'
+0.373 pass; H17' -0.000 [-0.03, +0.04] fail; rho* 0.99 [0.69, inf] = rho 0.99 (break-even; free loop reaches 0.912
at 5.4 calls vs VC 0.894); H19 fail (-0.059); H18'/H20 pass.
Registered set (Qwen PRM, 5 pairs): H16' 5/5, H17' 3/5 (G2 Phi, G3 1.5B, G4), H18' 5/5, H19 0/5, H20 5/5.
Decision rule (amendments 7/9): 3/5 < 2/3, so the paper does not claim the checker beats the checker-free loop at
matched FLOPs; per pair: 3 wins, 1 tie (G3 7B), 1 loss (G2 Qwen-1.5B, matched at the 8-sample free loop's last point).
H19 fails on every pair: the hybrid is a negative result.

### Skywork (round-6 relaunch; deviation)
Cause of the round-5 OOM: PRM_MODEL.forward also computes lm_logits.float() over the 151k vocabulary. Kernels re-pushed
02:16Z with the value head applied to the base transformer's last hidden state, one sample at a time, Skywork only
(commit 00c54ae). All four finished (17-37 min); scores agree with the round-5 partial rows to <= 0.0014 (72 rows).
Merged into the local samples files (sky / sky_tokens). rho (stage 82 g): G2 Qwen 0.98, G2 Phi 0.38, G3 1.5B 0.98,
G3 7B 0.20, G4 0.20. Amendment 9 says failed kernels are reported as missing, not replaced, so these pairs are a
deviation, reported separately and kept out of the decision rule. G2 Qwen: H17' +0.051 [-0.01, +0.12] fail; G2 Phi
+0.152 pass; G4 +0.183 pass; H16', H18', H20 pass and H19 fails on all three. G3 Skywork: see below.
An environment reset at ~03:30Z killed the running analyses (G4-Skywork stage 85, G3-Skywork 85/87); restarted at
13:05Z from the cached features (class caches of G3 copied from the Qwen-PRM pairs: classes, labels and log-probs do
not depend on the checker; stage 87 asserts they reproduce stage 85's orders).

### Stage 81 / 83 / 84 on G2-G4 (Qwen PRM)
Stage 81 run with --checker-ratio = rho and KV 8 (G3: 32). H5 0/5, H6 4/5 (not G4), H7 3/5 (G2 Qwen 0.125, G4
0.105), H9 5/5 (stage 83 extended), H10 5/5, H11 5/5, H12 4/4 MATH-500 pairs (G4 outside scope, also holds), H15 4/5.

### Erratum heading
The amendment-9 erratum (committed 01:50:39Z) said it was written before any G2-G4 checker score was analysed; G4 had
been analysed at ~20:54Z on 2026-11-30. Correction appended to PREREGISTRATION.md (c3efac7). No rule changed.

### Amendment 10 (scale-up), committed 810d23b before any launch
S1 Qwen2.5-Coder-7B on HumanEval+/MBPP+ (exact unit-test checker), S2 Qwen2.5-14B-Instruct-AWQ, S3 Llama-3.1-8B
(unsloth mirror), S4 Mistral-7B-v0.3 on MATH-500, 16 samples, both PRMs. The code harness was tested on the 542
canonical solutions before launch (541 pass label and base tests; HumanEval/32 fails outside EvalPlus's harness and is
dropped, as registered). Launch log: S2/S4 pushed 02:34Z, S1/S3 02:55Z as the Skywork kernels freed slots; all four
failed before generating with `cannot import name 'LLM' from 'vllm'`. Two fixes that did not help (vllm pinned to
0.34.0; torchaudio kept) were pushed at 02:59Z and 03:11Z. Root cause: the template writes the code-generation script
as /tmp/code.py, which shadows the stdlib module `code` for every script run from /tmp (gen.py included). Renamed
to codegen.py (3ebfcf6); S3/S4 relaunched 03:26Z, S1/S2 13:04Z. No generation output of any S-run exists; they are
reported as pre-registered and pending in the paper.

### G3 with the Skywork PRM (deviation), finished 13:2xZ
G3 1.5B: H17' +0.071 [+0.02, +0.14] pass (rho 0.98); G3 7B: H17' +0.194 [+0.09, +0.31] pass (rho 0.20; rho* 0.61
[0.37, 0.97], uncensored: the cheap checker pays where the 7B PRM broke even). Skywork overall: H17' 4/5 (fails G2
Qwen-1.5B), H16'/H18'/H20 5/5, H19 0/5 (largest P(risk>eps): lac 0.077, hybrid 0.087). Pooled with the registered
Qwen-PRM pairs H17' would pass 7/10; reported only as a sensitivity analysis because the Skywork pairs are a deviation.

## 2026-12-01 (round 7): scale-up S2-S4 downloaded and analysed under amendment 10

### Download (status checked 20:36Z: S2, S3, S4 COMPLETE; S1 `cc3-code-qwencoder7b` RUNNING)
- S3 `harshitsaini1/cc3-math500-llama8b`: downloaded 2026-12-01T20:36:47Z-20:36:53Z (kernel run 239.6 min).
- S4 `harshdubey123/cc3-math500-mistral7b`: downloaded 20:36:53Z-20:37:02Z (187.4 min).
- S2 `harshdubey123/cc3-math500-qwen14b-awq`: downloaded 20:37:02Z-20:37:08Z (296.8 min).
Into data/external/kaggle/<slug>/ (gitignored). Each run.log ends "done"; both checker passes rc=0; the only ERROR
lines in the kernel logs are vLLM's "Cannot use FA version 2" notice on T4 (falls back to another attention backend).

### Sanity checks (before any analysis)
| run | rows | problems x samples | acc | pass@16 | length-capped | qprm mean (sd) | sky mean (sd) | AUROC qprm / sky |
|---|---|---|---|---|---|---|---|---|
| S2 Qwen2.5-14B-AWQ | 8000 | 500 x 16 (k 0..15 all) | 0.744 | 0.908 | 543 | 0.727 (0.371) | 0.515 (0.349) | 0.94 / 0.91 |
| S3 Llama-3.1-8B | 8000 | 500 x 16 | 0.463 | 0.804 | 1434 | 0.420 (0.417) | 0.355 (0.346) | 0.92 / 0.93 |
| S4 Mistral-7B-v0.3 | 8000 | 500 x 16 | 0.133 | 0.522 | 817 | 0.118 (0.242) | 0.135 (0.202) | 0.86 / 0.91 |
No missing or NaN checker score, checker token counts present on every row, 4.4k-8.0k distinct values per score
column (non-degenerate). Encoding: files decode as UTF-8, no U+FFFD, no NUL, no byte-level markers (Ġ, Ċ, Ã, â€),
unlike R4. Grading: 10 random rows per run compared by hand with the MATH-500 gold (30 rows): every label agrees
(e.g. "1/8." and "\frac{3}{24}" vs gold \frac{1}{8} graded correct; "No solution" vs 46 wrong). 1/0/2 rows with no
parsed answer (graded wrong). AUROCs are Monte Carlo estimates (200k pairs), descriptive only. None of the three is
saturated (acc <= 0.85); S4 is a low-accuracy generator (MATH-500 accuracy of Mistral-7B is in this range).

### S1 (code) finished during the round
`harshitsaini1/cc3-code-qwencoder7b` was COMPLETE at 21:44Z (kernel 456.0 min; both checker passes rc=0); downloaded
2026-12-01T21:44:29Z-21:44:35Z. Sanity: 8,656 rows = 541 tasks x 16 (163 HumanEval+ without HumanEval/32, 378
MBPP+), k 0..15 complete, every finish "stop"; ut, qprm, sky present on every row (ut binary; qprm mean 0.717 sd
0.279, sky mean 0.144 sd 0.077, both non-degenerate but out of domain as registered); no U+FFFD or NUL. Accuracy
0.746 (HumanEval+ 0.843, MBPP+ 0.704), pass@16 0.889, 2.57 answer classes per task, no class mixes labels (as the
construction guarantees). Unit-test checker vs label: 6,389 pass/correct, 878 pass/wrong (base tests weaker than the
plus tests), 1,324 fail/wrong, 65 fail/correct (64 of them on five tasks, Mbpp/87, 737, 794, 612 and HumanEval/95, where
the original base test and EvalPlus's corrected plus test disagree). Grading check: the kernel's own grading code,
re-run locally on 10 random rows and on one fail/correct row from each of those five tasks, reproduced label, ut and
answer class on 15 of 15. (Code tasks have no single gold answer; this checks the harness, not EvalPlus itself.)
rho (stage 82 g, Qwen2.5-Coder-7B counted as 7.62e9 parameters): qprm 0.954, sky 0.176, ut 0 as registered.

### Analysis runs (stages 85, 87, 81 as registered, KV 16; scripts unchanged since amendment 10 except stage 82's
run table and stage 84/80's pair lists)
S2-S4 started 20:38Z (six pairs in parallel, one thread each); S1 started ~21:50Z with `--domain qa`.

### Confirmatory results, S1-S3 (results/certified_consistency/hypotheses_g.md; eps 0.2, KV 16)
Accuracies after answer grouping: S1 0.741 (code), S2 0.739/0.74, S3 0.47; none saturated.
- S2 Qwen2.5-14B-AWQ / qprm (rho 0.51): H16' +0.375 [+0.30, +0.46] pass; H17' +0.095 [+0.04, +0.21] pass; H18' pass
  (0.000); H19 fail (hyb - VC -0.053 [-0.09, -0.03]); H20 pass. rho* 0.96 [0.65, inf] (21% censored), above rho.
- S2 / sky (rho 0.10): H16' +0.317 pass; H17' +0.260 [+0.15, +0.36] pass; H18' pass; H19 fail (-0.069); H20 pass;
  rho* 0.61 [0.42, 1.14].
- S3 Llama-3.1-8B / qprm (rho 0.97): H16' +0.321 pass; H17' +0.160 [+0.06, +0.27] pass; H18' pass (0.073); H19 fail
  (-0.049); H20 pass (0.083); rho* inf (98% censored).
- S3 / sky (rho 0.19): H16' +0.269 pass; H17' +0.209 [+0.12, +0.32] pass; H18' pass; H19 fail (-0.046); H20 pass.
- S1 code / ut (rho 0): H16' = H17' = H21 +0.403 [+0.18, +0.64] pass; H18' FAILS (largest P(risk > eps) of the
  learned free loop 0.117 at Kmax 12; 0.110 at 8 and 16; 300 draws, MC s.e. ~0.018); H19 fail (hyb - VC -0.067
  [-0.15, -0.01]; hyb - free +0.223 passes); H20 pass. The free loop's failure of H18' is shared by the three S1 pairs
  (same checker-free rule).
- S1 / qprm (rho 0.95, out of domain): H16' +0.035 [-0.32, +0.35] fail; H17' -0.122 [-0.39, +0.02] fail; H18' fail
  (0.117); H19 fail; H20 pass.
- S1 / sky (rho 0.18, out of domain): H16' -0.342 [-0.59, +0.08] fail; H17' -0.354 [-0.61, -0.01] fail (free loop
  better); H18' fail; H19 fail; H20 pass.
Share-loop H16-H18 (amendments 7/8): pass on S2, S3 and S1/ut; H16/H17 fail on S1/qprm and S1/sky.
Descriptive split of S1 (no separate stage 85/87 runs; compute): HumanEval+ 163 tasks, accuracy 0.843, pass@16 0.939,
unit-test pass precision 0.955, recall 0.995; MBPP+ 378 tasks, 0.704, 0.868, 0.844, 0.987.

### Confirmatory results, S4, and the amendment-10 decision rules
- S4 Mistral-7B / qprm (rho 0.98): H16' = H17' +0.064/+0.063 [+0.01, +0.14] pass; H18' pass (0.003); H19 fail; H20
  pass (0.063). Nearly degenerate: at eps 0.2 no learned free loop certifies anything (coverage 0 at every Kmax; aac
  0.007), VC-loop@4 answers 0.064; rho* censored (96%).
- S4 / sky (rho 0.19): H16' = H17' +0.032 [+0.000, +0.109] fail (lower bound not above 0); H18' pass; H19 fail; H20 pass.
Summary over the nine pairs: H16' 6/9, H17' 6/9 (S1/ut, S2 x2, S3 x2, S4/qprm), H18' 6/9 (fails on the three S1 pairs,
0.117), H19 0/9, H20 9/9, H21 pass.
Decision rule (amendments 7/9/10, two thirds of pairs on H17'): (1) scale-up 6/9 = exactly 2/3: met. (2) pooled with
G2-G4's five registered Qwen-PRM pairs: 9/14 = 0.64: not met. Sensitivity adding the five G2-G4 Skywork pairs
(deviation): 13/19 = 0.68. The paper claims a matched-FLOPs win on the scale-up set as registered and not on the pooled
set. Per pair over the 14 registered: 9 wins, interval including 0 on 3 (G3 7B, S1/qprm, S4/sky), below 0 on 2 (G2
Qwen-1.5B, S1/sky).
Stage 81 (S1-S3; S4 still running at 00:15Z): H5 0/7, H6 1/7 (S3/sky), H7 6/7 (S3/qprm 0.105), H11 2/7 (S3 x2), H12
4/4 in scope (S2, S3), also on S1/qprm outside scope.
S4 stage 81 (both PRMs, started 00:08-00:09Z) was killed by an environment reset before finishing (no output;
processes gone at 05:17Z). Not rerun this round; S4's H5-H7, H11, H12 are pending and the paper says so. Stages 85/87
(H16'-H20, the decision rules) are complete for all nine pairs.

## 2026-12-02 (round 8): S4 stage 81 rerun, review pass on paper 2

### S4 stage 81 (rerun)
Relaunched 05:21Z with the S2/S3 invocation (`--samples .../cc3-math500-mistral7b/exp/samples.jsonl --checker
{qprm,sky} --checker-ratio <stage 82 rho> --kv 16`; rho qprm 0.9756785680576141, sky 0.1921039994543478), one thread
each, logs results/logs/81_s4_mistral7b_{qprm,sky}.log; both finished 06:32Z (grouping: 77,778 math-verify calls, 92
timeouts, 14 errors; accuracy 0.133, mean c(q) 0.067). results/certified_consistency/s4_mistral7b_{qprm,sky}; stage 84
and stage 80 (hybrid) rerun. qprm / sky: H5 fail / fail (+0.020 [-0.15, +0.20]; +0.006); H6 fail / fail (+0.022
[+0.000, +0.167]; +0.014 [+0.000, +0.133]); H7 pass / pass (0.085 wvote@4 at 0.2; 0.080 check@4 at 0.3); H10 pass;
H11 fail / fail (+0.113 [+0.000, +0.212]; +0.043 [+0.000, +0.191]); H12 FAIL / FAIL (single bar P 0.090 / 0.075 at
eps 0.2, answering 4.8% / 4.0%; CAR, VC 0.00); H15 fail / fail (loop and VC-loop valid, 0.06/0.05 and 0.025/0.035,
but loop-CAR +0.134 [+0.000, +0.238] and +0.057 [+0.000, +0.211]: CAR certifies nothing). Degenerate: vote@3 0.000,
vote@8 0.001 coverage at 0.2, so every interval against the vote starts at exactly 0. Loop rules valid at every eps
(max 0.06). Scale-up totals (9 pairs): H5 0/9, H6 1/9, H7 8/9, H10 9/9, H11 2/9, H12 4/6 in scope (S2, S3; fails S4
x2; also S1/qprm outside scope), H15 4/9. Decision rules (stage 87) unchanged: 6/9 met, 9/14 not met.

### Paper revisions from a reviewer pass (no new runs)
- Remark "Where the search starts": the implemented Learn-then-Test skips grid points with fewer than 20 accepted
  questions, so the search start depends on the calibration scores; Prop. 3 assumes a start fixed in advance. Not
  proven harmless; the exact-population check runs the implemented procedure, so the reported validity measures it.
- Corollary (value of the checker) restated with the constrained minimum of generator calls and given a proof; the
  old wording ("rho* is the checker's value of information") was not a theorem.
- Hypothesis key table; H13 (Skywork, G2/G3, stage 81) was never evaluated and the paper now says so; H14 only in part.
- Decision-rule sensitivity (not registered): without the nearly degenerate S4/qprm pair the scale-up count is 5/8.
- Tab. hyb: the -1.00 lower end of rho* on S4 comes from resamples where VC-loop certifies nothing.
- Monte Carlo resolution of the 200-draw validity check stated (true 0.10 shows as ~0.06-0.14).
- Related work: Chow's reject rule, Wald-Wolfowitz, RCPS, conformal MCQA, KnowNo, FrugalGPT, AlphaCode, CodeT,
  Reflexion, LLM-as-judge, semantic uncertainty, Kadavath et al.

### PROPOSALS (not run; designs only)
- PROPOSAL P1, agentic / coding repair loop. HumanEval+ and MBPP+ (541 tasks), Qwen2.5-Coder-7B, K = 4 attempts where
  attempt k sees the failing base-test output of attempt k-1 (attempts are no longer i.i.d. given the task, so
  Prop. 1 does not apply but Prop. 3 does: the loop's delivered program is still a function of the task's draws).
  Checker: base tests (free) and, separately, an LLM judge; label: EvalPlus plus tests. Registered before launch:
  (a) a single bar calibrated on first attempts has P(risk > eps) > 0.10 at eps 0.1 and 0.2; (b) the loop-level bar
  holds 0.10; (c) VC-loop against the learned free loop at matched FLOPs, with the judge priced by FLOPs and by
  measured latency. 16 independent repair chains per task for the exact-population check. Cost: about the S1 kernel
  (7.6 h on 2x T4) times 4 (sequential attempts). Would extend the claims beyond i.i.d. resampling, the main gap.
- PROPOSAL P2, per-cell validity with more calibration data and more draws. (i) CPU only: rerun stages 81/85/87 with
  2,000 validity draws (MC s.e. 0.0067 at 0.10) on the cells where P(risk > eps) is 0.10-0.13 (H7, H18' on S1,
  VC-loop on R2/judge), so that "within Monte Carlo error" becomes a test. (ii) CPU only: the same with the search
  start fixed in advance (m_min = 0) to measure what the data-dependent start does (Remark "Where the search
  starts"). (iii) GPU: MATH full test set (5,000 problems, 16 samples) for one generator, so per-attempt CAR has
  enough calibration questions per fold (Remark "Why attempt-indexed bars starve" predicts starvation below ~1/3
  reach rate at n = 250; at n = 2,500 that threshold drops to ~3%).
- PROPOSAL P3, wall-clock latency. Measure generator decode and checker prefill time per call on the same GPU with
  vLLM for the S2-S4 pairs and report rho in seconds next to rho in FLOPs; the matched-calls comparison is currently
  only a latency proxy.
- PROPOSAL P4, H13. Run stage 81 on the five re-scored G2-G4 Skywork pairs (CPU) and report H13 as a deviation.
