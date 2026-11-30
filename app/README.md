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

Ask a question about your own document. The answer is checked sentence by sentence against the
document (LettuceDetect); unsupported answers are retried, trimmed or declined. The strictness
setting is a hallucination budget calibrated on human-labelled RAGTruth answers
(`scripts/71_risk_control.py`).

## Run locally

```bash
pip install -r app/requirements.txt
set LLM_API_KEY=...            # optional: a free Groq key; without it only "Check an answer" works
python app/app.py               # http://127.0.0.1:7860
```

`LLM_BASE_URL` and `LLM_MODELS` (comma-separated: your model first, then fallbacks) switch to any
OpenAI-compatible endpoint (default: Groq, `openai/gpt-oss-20b,openai/gpt-oss-120b`).

## Deploy as a Hugging Face Space

Free accounts can no longer create CPU Gradio Spaces (late 2026); use ZeroGPU (verified account older
than 30 days, at most 2 Spaces) or run locally / on Colab with `demo.launch(share=True)`.

1. Create a new Space (SDK: Gradio, hardware: ZeroGPU).
2. Upload `app/app.py`, `app/calibration.json`, `app/requirements.txt`, this `README.md`, and the
   folder `src/` (it needs `src/__init__.py` and `src/recovery/`).
3. Space settings → Secrets: add `LLM_API_KEY`.
