---
title: Grounded Answer
emoji: 🔎
colorFrom: blue
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

# Grounded Answer

This legacy research demo drafts answers to questions about a document and uses LettuceDetect to
flag sentences. A low score means the detector did not flag the sentence at the chosen cutoff. It
does **not** establish that the sentence is true, complete, or supported by the document. Missing,
invalid, or incomplete detector results do not pass the screen.

The strictness options set historical score cutoffs from the RAGTruth experiment
(`scripts/71_risk_control.py`); they are not target or guaranteed hallucination rates for this
app, endpoint, retry count, or user document. “Ask” screens drafts across the configured model
chain and may show an excerpt that omits flagged sentences after retries. Trimming changes the
response policy and may change meaning; the trimmed output is **not calibrated**.

## Run locally

```bash
pip install -r app/requirements.txt
export LLM_API_KEY=...    # optional; only Ask needs a key
python app/app.py         # http://127.0.0.1:7860
```

On Windows PowerShell, set the key with `$env:LLM_API_KEY = '...'`.

`LLM_BASE_URL` and `LLM_MODELS` (comma-separated) configure the OpenAI-compatible endpoint and
model chain (default: Groq, `openai/gpt-oss-20b,openai/gpt-oss-120b`). “Ask” sends the question
and up to the first 2,500 words of your document as context to that endpoint. Avoid sensitive
documents unless you are authorized to send them there. “Check an answer” scores locally in the
app process without calling the configured generation endpoint; model weights may download on
first use.

## Deploy as a Hugging Face Space

Use a Gradio Space with CPU resources able to run the detector. Place `app.py`,
`calibration.json`, `requirements.txt`, this README, and `src/` at the Space root, preserving
`src/__init__.py` and `src/recovery/`. Add `LLM_API_KEY` as a Space secret for “Ask”.
