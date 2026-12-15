# CHOKE live demo

A dashboard and API that run one question through the **same** LLM twice, on **one shared first answer**:

| Arm | What it does |
|---|---|
| **Baseline** | Delivers the first generated answer unchanged. |
| **CHOKE** | Verifies that same answer with LettuceDetect (ModernBERT, real inference). If any sentence scores at or above the threshold, it **restarts** generation from the same prompt (no feedback, no repair, no backtracking), up to the attempt cap, then **abstains**. |

Everything shown is measured: model outputs, token counts from the provider's `usage`, latencies, verifier scores per
sentence, timestamps. Nothing is simulated or hardcoded.

## What a result means (and does not mean)

* **`released_gate_passed`**: the verifier found no sentence at or above τ. It is **not** a factual guarantee and **not** a
  statistical certificate for this generator.
* **`abstained`**: no attempt passed. Reasons are listed per attempt: `rejected_unsupported`, `refusal`, `empty`,
  `truncated` (finish reason `length`), `verifier_incomplete` (source + answer longer than the detector's 4,096 tokens, or
  not every answer character scored), `verifier_error`, `inference_error`.
* Refusals and "the document does not say" answers, empty answers, truncated answers, incomplete verifier coverage and
  inference failures never count as substantive deliveries. The baseline shows them as `delivered_refusal`,
  `delivered_empty`, `delivered_truncated` or `inference_error`.
* τ comes from `app/car.json` (loop-level bar, `scripts/74_car.py`), calibrated on six **archived** RAGTruth generators.
  It does **not** transfer to a new generator, live traffic, a changed threshold or an adaptive policy. At the default
  budget 0.2, its held-out violation rate is 14% against δ = 0.1, and the Evidence tab marks this.
* The verifier reads the RAGTruth QA format it was trained on: question, document and answer. The generator gets a
  plainer "grounded" prompt by default. Select "RAGTruth QA instruction" to send the generator the exact RAGTruth prompt.
* Only the model's visible answer is shown. Provider reasoning fields are dropped, and `<think>` blocks are stripped.

## Run it

### macOS / Linux

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # Apple Silicon: pip install torch
pip install -r requirements-demo.txt
python scripts/download_verifiers.py            # LettuceDetect, ~600 MB, once
python scripts/download_verifiers.py --minicheck  # optional MiniCheck-RoBERTa-Large
ollama pull llama3.2:3b                         # local generator (https://ollama.com/download)
export GROQ_API_KEY=...                         # optional; never write it into a file in the repo
python -m choke.server                          # http://127.0.0.1:8787
```

### Windows (one command)

```powershell
powershell -ExecutionPolicy Bypass -File .\start_choke.ps1              # first run: venv, packages, weights, Ollama model
powershell -ExecutionPolicy Bypass -File .\start_choke.ps1 -Offline     # afterwards: no network
$env:GROQ_API_KEY = "gsk_..."                                           # optional, this shell only
```

### Offline Ollama on Windows

On a machine with internet (same OS), run `ollama pull llama3.2:3b`. Then:

```powershell
powershell -File scripts\windows\setup_ollama_offline.ps1 -Export E:\ollama-models
```

Install Ollama on the offline machine, then:

```powershell
powershell -File scripts\windows\setup_ollama_offline.ps1 -Import E:\ollama-models
```

Verifier weights are offline too. Copy `%USERPROFILE%\.cache\huggingface\hub` from the online machine. Then
`start_choke.ps1 -Offline` sets `HF_HUB_OFFLINE=1`.

### Docker

```bash
docker compose up --build     # choke on :8787 + ollama on :11434; then: docker compose exec ollama ollama pull llama3.2:3b
```

## Providers

| Provider | Endpoint | Key | Default model |
|---|---|---|---|
| groq | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` (or `LLM_API_KEY`) | `openai/gpt-oss-20b` (`GROQ_MODEL`) |
| ollama | `http://127.0.0.1:11434/v1` (`OLLAMA_BASE_URL`) | none | `llama3.2:3b` (`OLLAMA_MODEL`) |
| custom | `CUSTOM_LLM_BASE_URL` | `CUSTOM_LLM_API_KEY` | `CUSTOM_LLM_MODEL` |

At startup the server lists each endpoint's `/models` and reports whether the default model is served. It also warms
LettuceDetect. Keys are read from the environment only, and no API response contains them.

## Dashboard

One scrolling page, dark, with design notes in `docs/DESIGN_RESEARCH.md`. The loader follows real readiness (server,
providers, LettuceDetect), and *Enter anyway* skips it.

1. **Hero.**
2. **How it works**, in three steps.
3. **Live.** Pick one of ten examples, or paste a question and document. You can also upload `.txt`, `.md` or `.pdf`
   (`POST /api/extract`, 10 MB, first 30,000 characters). Press *Run both* or ⌘/Ctrl+Enter.
   * Left: the first answer, shipped unchecked. Right: CHOKE, with one pill per attempt. Flagged sentences get a wavy
     underline.
   * A plain-language verdict gives the extra calls, seconds and tokens the check cost. You label each side
     right/wrong.
   * **Click any sentence** to see which source sentences support it. This calls `POST /api/explain`, which runs real
     MiniCheck inference: whole-document support plus the top three source sentences. It is evidence, not the gate.
   * Settings and the full event trace (JSON download) are folded away.
4. **Evidence.** The exact archived RAGTruth replay, with bootstrap CIs.
5. **Theorem.** Identification bands and the actual loop risk, followed by the exact binomial audit.
6. **Limits**, including the held-out δ violation, plus the source file hashes.

*History* (nav) opens a drawer with every SQLite run, CSV/JSON export and *Run all 10 examples*. All motion stops
under `prefers-reduced-motion`.

## Theory implemented (`choke/theory.py`)

Fixed pool of n candidates per source, uniformly random order, and the same τ at every attempt:
`P(deliver) = 1 − C(n−m, K)/C(n, K)`. The delivered answer is uniform over the m passing candidates.

The transfer identity is `R_K = mix·R_1 + (1−mix)·L`, with `mix = C_1/C_K`.

* **Nesting-only bounds**: `[C_1R_1/C_K, (C_1R_1 + C_K − C_1)/C_K]`.
* **Finite-pool projection bounds** (LP): these are sharp for the pool-size histogram, `C_1`, `A_1` and `C_K`. On the
  archive (LettuceDetect, τ = 0.5, K = 3) they reproduce the research branch's 9.34% / 23.55% worlds, and a test checks
  this.
* **Paired identification**: point identification from labelled runs on both policies.
* **Exact binomial audit**: safe, unsafe or undecided, with a Clopper–Pearson interval.

The first three give identification intervals. The audit gives statistical intervals.

Assumption checks:

* Fixed pool: one score and one label per candidate.
* Pool size ≥ K.
* Prefix-invariant bar.
* Uniform ordering: holds by design in the exact replay. For recorded orders, a permutation check plus a diagnostic
  chi-square.

## Recorded live results

`scripts/90_live_batch.py` writes one JSONL per run to `results/live_demo/`. Every question is recorded, including
abstentions and failures, with full traces and no labels. Correctness is judged only by a human against the reference.

## Tests

```bash
python -m pytest tests -q                                # deterministic: no network, no weights (test doubles in-file)
CHOKE_LIVE=1 python -m pytest tests/test_live_smoke.py   # real provider + real LettuceDetect
CHOKE_E2E=1 python -m pytest tests/e2e                   # Playwright browser test, real server + real LettuceDetect
                                                         # (LLM upstream = deterministic test double)
```

Run `playwright install chromium` once before the e2e test.
