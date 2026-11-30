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
