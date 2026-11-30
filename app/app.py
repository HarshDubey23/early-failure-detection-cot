"""Grounded: ask a question about your own document and get an answer that was checked against it,
or an honest "I can't verify that". The reasoning is shown live, step by step.

It runs the paper's guarded chain (stage 72):
  1. an LLM answers from the document only;
  2. LettuceDetect scores every sentence for support in the document;
  3. if any sentence is unsupported, the next model in the chain tries (restart);
  4. when the attempts run out, unsupported sentences are removed, or the app declines.
By Proposition 3 the hallucination rate of what gets through is set by the threshold, not by the number of
attempts; attempts buy coverage. Thresholds come from app/calibration.json (stage 71).

Run:  python app/app.py          (set LLM_API_KEY for "Ask"; "Check an answer" needs no key)
Env:  LLM_API_KEY, LLM_BASE_URL (OpenAI-compatible, default Groq), LLM_MODELS (comma-separated chain)
"""
from __future__ import annotations

import html
import json
import os
import sys
import time
from pathlib import Path

import gradio as gr
import httpx

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]  # repo checkout, or a Space with src/ beside app.py
from src.recovery import prompts as P  # noqa: E402
from src.recovery.engine import LettuceDetector  # noqa: E402
from src.recovery.ragtruth import is_refusal, sentence_spans  # noqa: E402

CAL = json.loads((HERE / "calibration.json").read_text(encoding="utf-8"))
BUDGETS = {"Strict": "0.1", "Balanced": "0.2", "Lenient": "0.3"}
BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
# Attempt i uses MODELS[i % len]: your model first, others as fallbacks (the chain measured in stage 72)
MODELS = [m.strip() for m in os.environ.get("LLM_MODELS", "openai/gpt-oss-20b,openai/gpt-oss-120b").split(",") if m.strip()]
API_KEY = os.environ.get("LLM_API_KEY", "")
MAX_DOC_WORDS = 2500  # the detector reads 4,096 tokens; longer documents are cut (said in the UI)

SAMPLE_DOC = ("The Bhakra Dam is a concrete gravity dam on the Sutlej River in Himachal Pradesh, India. Construction "
              "began in 1948 and the dam was completed in 1963. It is 226 metres tall, and its reservoir, Gobind "
              "Sagar, can store about 9.3 billion cubic metres of water. The dam supplies irrigation water to "
              "Punjab, Haryana and Rajasthan, and its power stations have an installed capacity of 1,325 megawatts.")
SAMPLE_Q = "How tall is the Bhakra Dam and when was it finished?"
SAMPLE_BAD = ("The Bhakra Dam is 226 metres tall and was completed in 1963. It was designed by Sir M. "
              "Visvesvaraya and is the tallest dam in Asia.")

_det = None


def detector() -> LettuceDetector:
    global _det
    if _det is None:
        _det = LettuceDetector(CAL["detector"], device="cpu", batch_size=1)
    return _det


def threshold(budget: str) -> float:
    return float(CAL["thresholds"][BUDGETS[budget]])


def build_prompt(document: str, question: str) -> str:
    return P.qa_prompt(question.strip(), [" ".join(document.split()[:MAX_DOC_WORDS])])


def generate(prompt: str, model: str) -> str:
    r = httpx.post(f"{BASE_URL}/chat/completions", timeout=60, headers={"Authorization": f"Bearer {API_KEY}"},
                   json={"model": model, "temperature": 0.7, "max_tokens": 400,
                         "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def check(prompt: str, answer: str) -> list:
    """[(sentence text, P(unsupported)), ...]"""
    scores = detector().score(prompt, answer)["sent_scores"]
    return [(answer[a:b], s) for (a, b), s in zip(sentence_spans(answer), scores)]


def read_doc(text: str, file) -> str:
    return Path(file).read_text(encoding="utf-8", errors="ignore") if file is not None else (text or "")


# ------------------------------------------------------------------------------------------------
# Rendering: a live thinking trace and an answer card (plain HTML; styles in CSS below)
# ------------------------------------------------------------------------------------------------

E = html.escape
ICON = {"run": '<span class="ic spin"></span>', "ok": '<span class="ic ok">&#10003;</span>',
        "bad": '<span class="ic bad">&#10005;</span>', "info": '<span class="ic info"></span>'}


def chips(sents: list, tau: float) -> str:
    out = []
    for text, s in sents:
        if not text.strip():
            continue
        cls = "bad" if s >= tau else "ok"
        out.append(f'<div class="chip {cls}"><div class="bar"><i style="width:{100 * (1 - s):.0f}%"></i></div>'
                   f'<span class="cs">{100 * (1 - s):.0f}% supported</span><span class="ct">{E(text.strip())}</span></div>')
    return f'<div class="chips">{"".join(out)}</div>'


def trace(steps: list, t0: float, done: bool) -> str:
    secs = time.time() - t0
    items = "".join(f'<li class="st {k}">{ICON[k]}<div><div class="sl">{t}</div>{d}</div></li>' for k, t, d in steps)
    head = (f'<summary><span class="orb"></span><span class="shimmer">Thinking</span>'
            f'<span class="tm">{secs:.1f}s</span></summary>' if not done else
            f'<summary><span class="orb still"></span><span>Checked against your document in {secs:.1f}s</span>'
            f'<span class="tm">{len(steps)} steps</span></summary>')
    return f'<details class="think" {"open" if not done or len(steps) < 12 else ""}>{head}<ol>{items}</ol></details>'


def card(kind: str, title: str, body: str, receipt: list) -> str:
    rec = "".join(f"<span>{E(r)}</span>" for r in receipt)
    return f'<div class="card {kind}"><div class="badge">{title}</div><div class="ans">{body}</div><div class="rec">{rec}</div></div>'


def answer_body(sents: list, tau: float) -> str:
    keep = "".join(f'<span class="s">{E(t)}</span>' for t, s in sents if s < tau)
    gone = "".join(f'<span class="s cut">{E(t)}</span>' for t, s in sents if s >= tau and t.strip())
    return keep + (f'<div class="removed"><div class="rl">Removed: not supported by the document</div>{gone}</div>' if gone else "")


def expected_rate(budget: str) -> str:
    r = CAL.get("delivered", {}).get(BUDGETS[budget])
    return f"passing answers: ~{100 * r:.0f}% hallucinated in human-labelled tests" if r is not None else "strictness: " + budget


# ------------------------------------------------------------------------------------------------
# Flows (generators, so the trace updates live)
# ------------------------------------------------------------------------------------------------

def ask(text, file, question, budget, attempts):
    t0, steps = time.time(), []
    document = read_doc(text, file)
    if not document.strip() or not question.strip():
        raise gr.Error("Add a document and a question first.")
    if not API_KEY:
        raise gr.Error("No LLM_API_KEY is set, so I can't write answers here. Try 'Check an answer', or set the key.")
    tau, prompt, n_words = threshold(budget), build_prompt(document, question), len(document.split())
    cut = f" (first {MAX_DOC_WORDS:,} used)" if n_words > MAX_DOC_WORDS else ""
    steps.append(("ok", f"Read your document: {n_words:,} words{cut}", ""))
    best = None
    for i in range(int(attempts)):
        model = MODELS[i % len(MODELS)]
        steps.append(("run", f"Attempt {i + 1}: drafting with <b>{E(model)}</b>, using only the document", ""))
        yield trace(steps, t0, False), ""
        try:
            answer = generate(prompt, model)
        except httpx.HTTPError as e:
            steps[-1] = ("bad", f"Attempt {i + 1}: {E(model)} did not respond", f'<div class="sd">{E(str(e))[:160]}</div>')
            continue
        if is_refusal(answer):
            steps[-1] = ("ok", f"Attempt {i + 1}: {E(model)} says the document does not contain the answer", "")
            yield (trace(steps, t0, True),
                   card("none", "Not in your document", E(answer), [model, f"{time.time() - t0:.1f}s"]))
            return
        steps[-1] = ("run", f"Attempt {i + 1}: checking each sentence against the document", "")
        yield trace(steps, t0, False), ""
        sents = check(prompt, answer)
        bad = sum(s >= tau for t, s in sents if t.strip())
        steps[-1] = ("ok" if not bad else "bad",
                     f"Attempt {i + 1} ({E(model)}): " + ("every sentence is supported" if not bad else
                                                         f"{bad} of {len(sents)} sentences are not supported"),
                     chips(sents, tau))
        if not bad:
            yield (trace(steps, t0, True),
                   card("ok", "Verified", answer_body(sents, tau),
                        [model, f"attempt {i + 1} of {int(attempts)}", f"{time.time() - t0:.1f}s", expected_rate(budget)]))
            return
        if best is None or bad < best[0]:
            best = (bad, sents, model, i + 1)
        if i + 1 < int(attempts):
            steps.append(("info", "Not good enough: starting fresh with the next model (restart beats patching)", ""))
        yield trace(steps, t0, False), ""
    if best is None:
        raise gr.Error("Every model call failed. Check LLM_API_KEY / LLM_MODELS.")
    _, sents, model, k = best
    kept = [x for x in sents if x[1] < tau and x[0].strip()]
    if kept:
        steps.append(("info", f"Kept the best attempt ({k}) and removed its unsupported sentences", ""))
        yield (trace(steps, t0, True),
               card("trim", "Trimmed to what the document supports", answer_body(sents, tau),
                    [model, f"{int(attempts)} attempts", f"{time.time() - t0:.1f}s", expected_rate(budget)]))
    else:
        steps.append(("info", "No attempt had a supported sentence, so I'm declining instead of guessing", ""))
        yield (trace(steps, t0, True),
               card("none", "Declined", "I couldn't produce an answer that your document supports.",
                    [f"{int(attempts)} attempts", f"{time.time() - t0:.1f}s"]))


def check_only(text, file, question, answer, budget):
    t0 = time.time()
    document = read_doc(text, file)
    if not document.strip() or not answer.strip():
        raise gr.Error("Add a document and an answer to check.")
    tau = threshold(budget)
    steps = [("ok", f"Read your document: {len(document.split()):,} words", ""),
             ("run", "Checking each sentence of the answer against it", "")]
    yield trace(steps, t0, False), ""
    sents = check(build_prompt(document, question or "Summarise the document."), answer)
    bad = sum(s >= tau for t, s in sents if t.strip())
    steps[-1] = ("ok" if not bad else "bad",
                 "Every sentence is supported" if not bad else f"{bad} of {len(sents)} sentences are not supported",
                 chips(sents, tau))
    yield (trace(steps, t0, True),
           card("ok" if not bad else "trim", "Fully supported" if not bad else f"{bad} unsupported claim{'s' * (bad != 1)} found",
                answer_body(sents, tau), [f"{time.time() - t0:.1f}s", f"strictness: {budget}"]))


# ------------------------------------------------------------------------------------------------
# Page
# ------------------------------------------------------------------------------------------------

CSS = """
:root{--bg:#faf9f5;--panel:#ffffff;--ink:#1f1e1d;--mute:#6b6a66;--line:#e8e6dc;--acc:#c96442;--ok:#2f7d4f;
--okbg:#e9f5ee;--bad:#b3261e;--badbg:#fdecea;--amb:#9a6700;--ambbg:#fff4d6}
.dark{--bg:#1c1b19;--panel:#262522;--ink:#ecebe7;--mute:#a3a29c;--line:#3a3935;
--okbg:#1d3326;--badbg:#3a1f1d;--ambbg:#3a3019;--ok:#6fcf97;--bad:#f28b82;--amb:#f2c14e}
body,gradio-app{background:var(--bg)!important}
.gradio-container{background:var(--bg)!important;max-width:1180px!important;font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}
#hero h1{font-family:Georgia,"Times New Roman",serif;font-weight:500;font-size:2.3rem;margin:.2em 0 0;color:var(--ink)}
#hero p{color:var(--mute);margin:.2em 0 1em;font-size:1.02rem}
#hero .pill{display:inline-block;border:1px solid var(--line);border-radius:999px;padding:2px 10px;font-size:.8rem;color:var(--mute);margin-right:6px}
.think{border:1px solid var(--line);border-radius:14px;background:var(--panel);padding:10px 14px;margin:4px 0 12px}
.think summary{display:flex;gap:10px;align-items:center;cursor:pointer;list-style:none;color:var(--ink);font-size:.95rem}
.think summary::-webkit-details-marker{display:none}
.tm{margin-left:auto;color:var(--mute);font-size:.8rem;font-variant-numeric:tabular-nums}
.orb{width:14px;height:14px;border-radius:50%;background:radial-gradient(circle at 35% 35%,#f4b393,var(--acc));
box-shadow:0 0 0 0 rgba(201,100,66,.5);animation:pulse 1.4s ease-out infinite}
.orb.still{animation:none;box-shadow:none;opacity:.8}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(201,100,66,.45);transform:scale(.92)}70%{box-shadow:0 0 0 9px rgba(201,100,66,0);transform:scale(1)}100%{transform:scale(.92)}}
.shimmer{color:var(--ink);font-weight:500;animation:sh 1.6s ease-in-out infinite}
@keyframes sh{0%,100%{opacity:.45}50%{opacity:1}}
.think ol{list-style:none;margin:10px 0 2px;padding:0 0 0 6px;border-left:2px solid var(--line)}
.st{display:flex;gap:10px;padding:6px 0 6px 6px;animation:in .35s ease both;color:var(--ink);font-size:.9rem}
@keyframes in{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none}}
.ic{flex:0 0 18px;height:18px;border-radius:50%;display:inline-flex;align-items:center;justify-content:center;font-size:11px;margin-left:-16px;background:var(--panel)}
.ic.ok{background:var(--okbg);color:var(--ok)}.ic.bad{background:var(--badbg);color:var(--bad)}
.ic.info{border:2px solid var(--line)}
.ic.spin{width:18px;box-sizing:border-box;border:2px solid rgba(201,100,66,.25);border-top-color:var(--acc);animation:rot .8s linear infinite}
@keyframes rot{to{transform:rotate(360deg)}}
.sd{color:var(--mute);font-size:.8rem}
.chips{display:flex;flex-direction:column;gap:6px;margin-top:8px}
.chip{border:1px solid var(--line);border-radius:10px;padding:7px 10px;display:grid;grid-template-columns:90px 1fr;gap:2px 10px;align-items:center;animation:in .3s ease both}
.chip .bar{grid-row:1;height:5px;border-radius:3px;background:var(--line);overflow:hidden}
.chip .bar i{display:block;height:100%;background:var(--ok)}
.chip.bad .bar i{background:var(--bad)}
.chip .cs{grid-row:2;font-size:.72rem;color:var(--mute)}
.chip .ct{grid-row:1/3;grid-column:2;font-size:.86rem;color:var(--ink)}
.chip.bad{background:var(--badbg);border-color:transparent}
.card{border-radius:16px;padding:18px 20px;background:var(--panel);border:1px solid var(--line);animation:in .4s ease both}
.badge{display:inline-block;font-size:.78rem;font-weight:600;padding:3px 10px;border-radius:999px;margin-bottom:10px}
.card.ok .badge{background:var(--okbg);color:var(--ok)}.card.trim .badge{background:var(--ambbg);color:var(--amb)}
.card.none .badge{background:var(--line);color:var(--mute)}
.ans{font-family:Georgia,"Times New Roman",serif;font-size:1.12rem;line-height:1.65;color:var(--ink)}
.s{border-bottom:2px solid transparent;transition:border-color .2s}.card.ok .s:hover{border-bottom-color:var(--ok)}
.removed{margin-top:12px;padding-top:10px;border-top:1px dashed var(--line);font-family:ui-sans-serif,system-ui;font-size:.88rem}
.rl{color:var(--mute);font-size:.75rem;text-transform:uppercase;letter-spacing:.05em;margin-bottom:4px}
.s.cut{color:var(--bad);text-decoration:line-through;text-decoration-thickness:1px}
.rec{display:flex;flex-wrap:wrap;gap:6px;margin-top:14px}
.rec span{font-size:.75rem;color:var(--mute);border:1px solid var(--line);border-radius:999px;padding:2px 9px}
#go,#go2{background:var(--acc)!important;color:#fff!important;border:none!important}
footer{display:none!important}
@media (max-width:700px){#hero h1{font-size:1.8rem}.chip{grid-template-columns:1fr}.chip .ct{grid-row:auto;grid-column:1}}
"""

with gr.Blocks(title="Grounded") as demo:
    gr.HTML('<div id="hero"><h1>Grounded</h1><p>Answers from <b>your</b> document, and only from it. Every sentence '
            'is checked; anything unsupported is retried, removed, or declined. You can watch it think.</p>'
            '<span class="pill">−50 to −58% hallucination on open models (human-labelled)</span>'
            '<span class="pill">~90% of questions still answered</span></div>')
    with gr.Row(equal_height=False):
        with gr.Column(scale=5):
            doc = gr.Textbox(label="Your document", lines=14, placeholder="Paste notes, a chapter, a policy, an article…")
            upload = gr.File(label="or upload .txt / .md", file_types=[".txt", ".md"], type="filepath", height=90)
            budget = gr.Radio(list(BUDGETS), value="Balanced", label="How strict?",
                              info="Stricter = fewer unsupported answers, more 'I can't verify that'")
        with gr.Column(scale=6):
            with gr.Tab("Ask"):
                q = gr.Textbox(label="Question", placeholder="What do you want to know from the document?")
                with gr.Row():
                    attempts = gr.Slider(1, 4, value=3, step=1, label="Max attempts", scale=3)
                    go = gr.Button("Answer", elem_id="go", scale=2)
                think1, out1 = gr.HTML(), gr.HTML()
                go.click(ask, [doc, upload, q, budget, attempts], [think1, out1])
                q.submit(ask, [doc, upload, q, budget, attempts], [think1, out1])
            with gr.Tab("Check an answer"):
                q2 = gr.Textbox(label="Question (optional)")
                ans = gr.Textbox(label="Answer to check", lines=5, placeholder="Paste an answer from ChatGPT, a classmate, anywhere")
                go2 = gr.Button("Check it", elem_id="go2")
                think2, out2 = gr.HTML(), gr.HTML()
                go2.click(check_only, [doc, upload, q2, ans, budget], [think2, out2])
                gr.Examples([[SAMPLE_DOC, SAMPLE_Q, SAMPLE_BAD]], [doc, q2, ans], label="Try it: an answer with two invented claims")
    gr.HTML('<p style="color:var(--mute);font-size:.8rem;margin-top:18px">Detector: LettuceDetect-base (MIT), CPU. '
            'Strictness thresholds are calibrated on 2.7k human-labelled RAGTruth answers: a statistical target on data '
            'like that, not a promise for every answer. Research: github.com/HarshDubey23/early-failure-detection-cot</p>')

if __name__ == "__main__":
    demo.launch(css=CSS, theme=gr.themes.Base())
