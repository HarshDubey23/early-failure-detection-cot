"""choke server: an OpenAI-compatible proxy that puts the trust layer in front of any LLM, plus its console.

    set LLM_API_KEY=...            (any OpenAI-compatible upstream; Groq by default)
    set CHOKE_MODELS=llama-3.1-8b-instant,openai/gpt-oss-20b,llama-3.3-70b-versatile
    python -m choke.server         -> console at http://127.0.0.1:8787, API at http://127.0.0.1:8787/v1

Any OpenAI client integrates by changing its base URL. Responses are standard chat completions with an
extra "choke" field (status, certificate, attempts, per-sentence support). An answer that cannot be
verified comes back as a plain refusal, never as an unchecked guess.
"""
from __future__ import annotations

import functools
import json
import os
import re
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from . import risk
from .guard import Guard

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.recovery import prompts as P  # noqa: E402
from src.recovery.ragtruth import is_refusal, sentence_spans  # noqa: E402

UPSTREAM = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
API_KEY = os.environ.get("LLM_API_KEY", "")
MODELS = [m.strip() for m in os.environ.get(
    "CHOKE_MODELS", "llama-3.1-8b-instant,openai/gpt-oss-20b,llama-3.3-70b-versatile").split(",") if m.strip()]
CAL = json.loads((ROOT / "app" / "car.json").read_text(encoding="utf-8"))
DETECTOR = json.loads((ROOT / "app" / "calibration.json").read_text(encoding="utf-8"))["detector"]
DEFAULT_BUDGET = "0.2"
ABSTAIN = "I can't verify an answer to this from the provided sources."
MAX_DOC_WORDS = 2500        # the detector reads 4,096 tokens
ADAPT_EVERY, ADAPT_MIN = 50, 100

TRACES: deque = deque(maxlen=200)
FIRST_SCORES: list = []     # first-attempt verifier scores of live traffic: label-free drift signal
ADAPTED: dict = {}          # budget -> first-attempt threshold re-fitted to live traffic
DRIFT: dict = {}
_checks: dict = {}          # answer text -> [(sentence, risk)] from its last check
_det = None
_lock = threading.Lock()


def detector():
    global _det
    with _lock:
        if _det is None:
            from src.recovery.engine import LettuceDetector
            _det = LettuceDetector(DETECTOR, device="cpu", batch_size=1)
    return _det


NOT_IN_SOURCE = re.compile(
    r"(does not|doesn't|do not|don't) (contain|include|provide|mention|give|say|specify|state)|"
    r"(not|isn't|is not) (mentioned|provided|specified|stated|included|given)|no information|"
    r"(cannot|can't|unable to) (be )?(determine|answer|find|verify)", re.I)


def says_not_in_source(sentence: str) -> bool:
    """A sentence that only says 'the source doesn't say this' makes no claim, so it cannot hallucinate.
    Judged per sentence and only for short ones without a contrast, so claims next to it are still checked."""
    s = re.sub(r"^\W*(i['’]?m sorry|sorry|unfortunately)\W*(but\s+)?", "", sentence.strip().lower())
    return (bool(NOT_IN_SOURCE.search(s)) and len(s.split()) <= 30
            and not any(w in s for w in (" but ", "however", " although ", " though ")))


def verify(prompt: str, answer: str) -> float:
    """Risk that the answer contains a claim its sources do not support: the worst sentence's score."""
    if not answer.strip() or is_refusal(answer):
        _checks[answer] = []
        return 0.0
    scores = detector().score(prompt, answer)["sent_scores"]
    sents = [(answer[a:b].strip(), 0.0 if says_not_in_source(answer[a:b]) else float(s))
             for (a, b), s in zip(sentence_spans(answer), scores)]
    if len(_checks) > 500:
        _checks.clear()
    _checks[answer] = sents
    return max((s for _, s in sents), default=0.0)


def generate(model: str, messages: list, params: dict | None = None) -> str:
    if not API_KEY:
        raise RuntimeError("No upstream key: set LLM_API_KEY to let choke call a model.")
    body = {"model": model, "messages": messages, "temperature": 0.7, "max_tokens": 600,
            **{k: v for k, v in (params or {}).items() if k in ("temperature", "max_tokens", "top_p")}}
    r = httpx.post(f"{UPSTREAM}/chat/completions", json=body, timeout=90,
                   headers={"Authorization": f"Bearer {API_KEY}"})
    if r.status_code >= 400:
        raise RuntimeError(f"{model}: upstream returned {r.status_code}: {r.text[:200]}")
    text = r.json()["choices"][0]["message"]["content"] or ""
    # reasoning models may inline their thinking; only the answer is checked and returned
    return text.split("</think>")[-1].strip()


def make_guard(budget: str, messages: list, params: dict | None = None) -> Guard:
    budget = budget if budget in CAL["budgets"] else DEFAULT_BUDGET
    # the proxy honours the caller's model and retries on the least-correlated family; that is not the calibrated
    # (uniformly random) order, so its certificates carry covered = false
    g = Guard({m: (lambda p, m=m: generate(m, messages, params)) for m in MODELS}, verify, CAL, float(budget),
              order="decorrelated")
    if budget in ADAPTED:          # label-free shift estimate: one bar for the loop, flagged as not covered
        g.taus = [ADAPTED[budget]] * len(g.taus)
        g.adapted = True
    return g


def _adapt() -> None:
    """Refit the first-attempt threshold to live traffic, without labels (law-based shift adaptation)."""
    s = np.array(FIRST_SCORES[-2000:])
    src = np.asarray(CAL["calibration_scores"])
    DRIFT.update({"n": int(len(s)), "estimated_error_rate": round(risk.law_curve(src[:, 0], src[:, 1].astype(int), s)[1], 4),
                  "calibration_error_rate": round(float(src[:, 1].mean()), 4), "updated": time.time()})
    for b in CAL["budgets"]:
        ADAPTED[b] = risk.law_threshold(src[:, 0], src[:, 1].astype(int), s, float(b), np.random.default_rng(0))


def record(source: str, budget: str, result, t0: float, question: str = "") -> dict:
    tr = {"id": uuid.uuid4().hex[:10], "time": time.time(), "source": source, "budget": float(budget),
          "question": question[:300], "status": result.status, "output": result.output,
          "certificate": result.certificate, "ms": int((time.time() - t0) * 1000),
          "attempts": [{"k": i + 1, "model": a.model, "score": round(a.score, 4), "threshold": a.threshold,
                        "accepted": a.accepted, "text": a.output, "sentences": _checks.get(a.output, [])}
                       for i, a in enumerate(result.attempts)]}
    TRACES.appendleft(tr)
    if result.attempts:
        FIRST_SCORES.append(result.attempts[0].score)
        if len(FIRST_SCORES) >= ADAPT_MIN and len(FIRST_SCORES) % ADAPT_EVERY == 0:
            threading.Thread(target=_adapt, daemon=True).start()
    return tr


app = FastAPI(title="choke")


@app.on_event("startup")
def warm() -> None:
    # load the detector before the first request instead of during it
    threading.Thread(target=detector, daemon=True).start()


@app.get("/", response_class=HTMLResponse)
def console():
    return (Path(__file__).parent / "web" / "index.html").read_text(encoding="utf-8")


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": m, "object": "model", "owned_by": "upstream"} for m in MODELS]}


@app.post("/v1/chat/completions")
def chat(body: dict, request: Request):
    t0 = time.time()
    budget = str(body.get("choke_budget") or request.headers.get("x-choke-budget") or DEFAULT_BUDGET)
    messages = body.get("messages") or []
    text = "\n\n".join(m["content"] for m in messages if isinstance(m.get("content"), str))
    g = make_guard(budget, messages, body)
    try:
        res = g.run(text, first=body.get("model"))
    except RuntimeError as e:
        return JSONResponse({"error": {"message": str(e), "type": "upstream_error"}}, status_code=502)
    tr = record("api", budget, res, t0, messages[-1].get("content", "") if messages else "")
    content = res.output if res.status == "certified" else ABSTAIN
    model = res.attempts[-1].model if res.attempts else body.get("model", MODELS[0])
    cid = f"chatcmpl-choke-{tr['id']}"
    headers = {"X-Choke-Status": res.status, "X-Choke-Trace": tr["id"]}
    if body.get("stream"):
        def sse():
            for delta, fin in (({"role": "assistant", "content": content}, None), ({}, "stop")):
                yield "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": int(t0),
                                             "model": model, "choices": [{"index": 0, "delta": delta,
                                                                          "finish_reason": fin}]}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(sse(), media_type="text/event-stream", headers=headers)
    return JSONResponse({"id": cid, "object": "chat.completion", "created": int(t0), "model": model,
                         "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                      "finish_reason": "stop"}], "choke": tr}, headers=headers)


@app.post("/choke/run")
def run(body: dict):
    """Console: stream one question through the layer as server-sent events. With an `answer`, only check it."""
    t0 = time.time()
    budget = str(body.get("budget") or DEFAULT_BUDGET)
    doc = " ".join(str(body.get("document", "")).split()[:MAX_DOC_WORDS])
    q = str(body.get("question", "")).strip()
    prompt = P.qa_prompt(q, [doc])

    def ev(kind, data):
        return f"data: {json.dumps({'type': kind, **data})}\n\n"

    def events():
        if body.get("answer"):
            ans = str(body["answer"]).strip()
            s = verify(prompt, ans)
            tau = make_guard(budget, []).taus[0]
            yield ev("checked", {"score": s, "threshold": tau, "accepted": s < tau, "sentences": _checks.get(ans, [])})
            return
        g = make_guard(budget, [{"role": "user", "content": prompt}])
        try:
            for kind, x in g.stream(prompt, first=body.get("model") or None):
                if kind == "attempt":
                    yield ev("attempt", x)
                elif kind == "output":
                    yield ev("output", x)
                elif kind == "verdict":
                    yield ev("verdict", {"model": x.model, "score": x.score, "threshold": x.threshold,
                                         "accepted": x.accepted, "sentences": _checks.get(x.output, [])})
                else:
                    tr = record("console", budget, x, t0, q)
                    yield ev("result", {"trace": tr})
        except RuntimeError as e:
            yield ev("error", {"message": str(e)})

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/choke/evidence")
@functools.lru_cache(maxsize=1)
def evidence():
    """The research results the overview draws, read from the result files the scripts write (once per start)."""
    out, R = {}, ROOT / "results"
    if (R / "inflation" / "summary.json").exists():
        out["inflation"] = json.loads((R / "inflation" / "summary.json").read_text(encoding="utf-8"))
    if (R / "car" / "logo.csv").exists():
        lg = pd.read_csv(R / "car" / "logo.csv")
        out["held_out"] = lg[lg.method.isin(["answer-level", "CAR+shift"])][["target", "eps", "method", "pi", "coverage", "violation"]].to_dict("records")
    if (R / "guarded_chain" / "summary.csv").exists():
        g = pd.read_csv(R / "guarded_chain" / "summary.csv").set_index("policy")
        lead = lambda v: float(str(v).split()[0])  # noqa: E731
        out["outcome"] = [{"policy": p, "halluc": lead(g.loc[p, "delivered_halluc_%"]), "coverage": lead(g.loc[p, "coverage_%"])}
                          for p in ("none", "block") if p in g.index]
        b = CAL["budgets"].get(DEFAULT_BUDGET, {})
        if "heldout_pi" in b:   # choke as shipped: the loop-level bar at the default budget, measured on held-out sources
            out["outcome"].append({"policy": "choke", "halluc": 100 * b["heldout_pi"], "coverage": 100 * b["heldout_coverage"]})
    return out


@app.get("/choke/traces")
def traces():
    return list(TRACES)


@app.get("/choke/config")
def config():
    return {"models": MODELS, "upstream": UPSTREAM, "key_set": bool(API_KEY), "default_budget": DEFAULT_BUDGET,
            "detector": DETECTOR, "delta": CAL["delta"], "budgets": {b: {k: v for k, v in x.items()}
                                                                     for b, x in CAL["budgets"].items()},
            "adapted": ADAPTED, "drift": DRIFT}


def main() -> None:
    import uvicorn
    uvicorn.run(app, host=os.environ.get("CHOKE_HOST", "127.0.0.1"), port=int(os.environ.get("CHOKE_PORT", "8787")))


if __name__ == "__main__":
    main()
