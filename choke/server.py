"""choke server: an OpenAI-compatible proxy that puts the trust layer in front of any LLM, plus its console.

    set LLM_API_KEY=...            (any OpenAI-compatible upstream; Groq by default)
    set CHOKE_MODELS=llama-3.1-8b-instant,openai/gpt-oss-20b,llama-3.3-70b-versatile
    python -m choke.server         -> console at http://127.0.0.1:8787, API at http://127.0.0.1:8787/v1

Any OpenAI client integrates by changing its base URL. Responses are standard chat completions with an
extra "choke" field with screening metadata and attempts. Ordinary accepted outputs are heuristic,
not live certificates; certificate-required requests abstain before any model call.
"""
from __future__ import annotations

import contextlib
import functools
import json
import os
import re
import sys
import threading
import time
import uuid
from collections import deque
from numbers import Integral
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

from . import risk
from . import demo_api
from .guard import Guard, Verification, valid_score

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

TRACES: deque = deque(maxlen=200)  # Allowlisted metadata only.
_trace_lock = threading.Lock()
FIRST_SCORES: list = []     # first-attempt verifier scores of live traffic: label-free drift signal
ADAPTED: dict = {}          # budget -> first-attempt threshold re-fitted to live traffic
DRIFT: dict = {}


def detector():
    # one shared, warmed LettuceDetect instance for the proxy and the live demo
    return demo_api.S.verifiers.get("lettucedetect").det


from .compare import NOT_IN_SOURCE, says_not_in_source  # noqa: E402,F401 - kept importable here


def verify(prompt: str, answer: str) -> Verification | None:
    """Return request-local evidence for completely scored answer tokens."""
    if not answer.strip() or is_refusal(answer):
        return None
    spans = sentence_spans(answer)
    if not spans:
        return None
    try:
        result = detector().score(prompt, answer)
        if result.get("score_complete") is not True:
            return None
        chars = result.get("covered_chars")
        if isinstance(chars, bool) or not isinstance(chars, Integral) or not len(answer.rstrip()) <= chars <= len(answer):
            return None
        scores = list(result["sent_scores"])
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None
    if len(scores) != len(spans):
        return None
    valid = [valid_score(score) for score in scores]
    if any(score is None for score in valid):
        return None
    sents = tuple((answer[a:b].strip(), score) for (a, b), score in zip(spans, valid) if answer[a:b].strip())
    return Verification(max(score for _, score in sents), sents) if sents else None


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


def make_guard(requested_budget: str, messages: list, params: dict | None = None) -> Guard:
    normalized = valid_score(float(requested_budget)) if re.fullmatch(r"(?:[0-9]+\.?[0-9]*|\.[0-9]+)", requested_budget.strip()) else None
    key = str(normalized)
    budget = key if key in CAL["budgets"] else DEFAULT_BUDGET
    g = Guard({m: (lambda p, m=m: generate(m, messages, params)) for m in MODELS}, verify, CAL, float(budget),
              order="decorrelated", requested_budget=requested_budget)
    adapted = valid_score(ADAPTED.get(budget))
    if adapted is not None:    # Label-free shift heuristic, not live certification.
        g.taus = [adapted] * len(g.taus)
        g.adapted = True
    return g


def requested_budget(body: dict, key: str, header=None) -> str:
    value = body.get(key)
    if value is None:
        value = header if header is not None else DEFAULT_BUDGET
    return str(value)


def certification_required(*values) -> bool:
    """Do not interpret the strings 'false' and 'true' via general truthiness."""
    flags = []
    for value in values:
        if value is None:
            continue
        if isinstance(value, bool):
            flags.append(value)
        elif isinstance(value, (str, int)) and str(value).strip().lower() in ("true", "false", "1", "0"):
            flags.append(str(value).strip().lower() in ("true", "1"))
        else:
            raise ValueError("require_certificate must be true or false")
    return any(flags)


def _adapt() -> None:
    """Refit the first-attempt threshold to live traffic, without labels (law-based shift adaptation)."""
    s = np.array(FIRST_SCORES[-2000:])
    src = np.asarray(CAL["calibration_scores"])
    DRIFT.update({"n": int(len(s)), "estimated_error_rate": round(risk.law_curve(src[:, 0], src[:, 1].astype(int), s)[1], 4),
                  "calibration_error_rate": round(float(src[:, 1].mean()), 4), "updated": time.time()})
    for b in CAL["budgets"]:
        ADAPTED[b] = risk.law_threshold(src[:, 0], src[:, 1].astype(int), s, float(b), np.random.default_rng(0))


def record(source: str, result, t0: float, question: str = "") -> dict:
    requested = result.certificate["requested_budget"]
    effective = result.certificate["effective_budget"]
    tr = {"id": uuid.uuid4().hex[:10], "time": time.time(), "source": source, "budget": effective,
          "requested_budget": requested, "effective_budget": effective,
          "question": question[:300], "status": result.status, "output": result.output,
          "certificate": result.certificate, "ms": int((time.time() - t0) * 1000),
          "attempts": [{"k": i + 1, "model": a.model, "score": (round(a.score, 4) if a.score is not None else None), "threshold": a.threshold,
                        "accepted": a.accepted, "text": a.output, "sentences": a.sentences}
                       for i, a in enumerate(result.attempts)]}
    # This endpoint has no per-user authentication. Build an explicit allowlist;
    # raw requested_budget is also caller-controlled and must not be retained.
    with _trace_lock:
        TRACES.appendleft({
            "id": tr["id"], "time": tr["time"], "source": source, "status": result.status,
            "effective_budget": effective, "ms": tr["ms"], "attempt_count": len(result.attempts),
        })
    if result.attempts and result.attempts[0].score is not None:
        FIRST_SCORES.append(result.attempts[0].score)
        if len(FIRST_SCORES) >= ADAPT_MIN and len(FIRST_SCORES) % ADAPT_EVERY == 0:
            threading.Thread(target=_adapt, daemon=True).start()
    return tr


@contextlib.asynccontextmanager
async def lifespan(_app):
    demo_api.startup()      # provider availability checks and verifier warmup, in the background
    yield


app = FastAPI(title="choke", lifespan=lifespan)
app.include_router(demo_api.router)


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return (Path(__file__).parent / "web" / "dashboard.html").read_text(encoding="utf-8")


PAPERS = {"1": ROOT / "paper" / "main.pdf", "2": ROOT / "paper2" / "main.pdf", "3": ROOT / "paper3" / "main.pdf"}


@app.get("/paper.pdf")
def paper():
    return paper_n("2")


@app.get("/teaser.png")
def teaser():
    return FileResponse(ROOT / "results" / "figures" / "fig0_story.png", media_type="image/png")


@app.get("/papers/{n}.pdf")
def paper_n(n: str):
    f = PAPERS.get(n)
    if not f or not f.exists():
        return JSONResponse({"detail": "paper PDF not bundled"}, status_code=404)
    return FileResponse(f, media_type="application/pdf", filename=f"choke_paper{n}.pdf")


@app.get("/papers/{n}.png")
def paper_cover(n: str):
    """First page of the paper as a PNG, rendered once from the bundled PDF."""
    f = PAPERS.get(n)
    if not f or not f.exists():
        return JSONResponse({"detail": "paper PDF not bundled"}, status_code=404)
    out = ROOT / "var" / f"paper{n}_cover.png"
    if not out.exists() or out.stat().st_mtime < f.stat().st_mtime:
        import fitz
        out.parent.mkdir(parents=True, exist_ok=True)
        with fitz.open(f) as pdf:
            pdf[0].get_pixmap(dpi=110).save(out)
    return FileResponse(out, media_type="image/png")


@app.get("/console", response_class=HTMLResponse)
def console():
    return (Path(__file__).parent / "web" / "index.html").read_text(encoding="utf-8")


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": m, "object": "model", "owned_by": "upstream"} for m in MODELS]}


@app.post("/v1/chat/completions")
def chat(body: dict, request: Request):
    t0 = time.time()
    budget = requested_budget(body, "choke_budget", request.headers.get("x-choke-budget"))
    try:
        strict = certification_required(body.get("require_certificate"), body.get("choke_require_certificate"),
                                        request.headers.get("x-choke-require-certificate"))
    except ValueError as e:
        return JSONResponse({"error": {"message": str(e), "type": "invalid_request_error"}}, status_code=400)
    messages = body.get("messages") or []
    text = "\n\n".join(m["content"] for m in messages if isinstance(m.get("content"), str))
    g = make_guard(budget, messages, body)
    try:
        res = g.run(text, first=body.get("model"), require_certificate=strict)
    except RuntimeError as e:
        return JSONResponse({"error": {"message": str(e), "type": "upstream_error"}}, status_code=502)
    tr = record("api", res, t0, str(messages[-1].get("content", "")) if messages else "")
    content = res.output if res.status == "accepted_uncertified" else ABSTAIN
    model = res.attempts[-1].model if res.attempts else (body.get("model") or next(iter(MODELS), "choke"))
    cid = f"chatcmpl-choke-{tr['id']}"
    headers = {"X-Choke-Status": res.status, "X-Choke-Trace": tr["id"], "Cache-Control": "no-store"}
    if body.get("stream"):
        def sse():
            for delta, fin in (({"role": "assistant", "content": content}, None), ({}, "stop")):
                yield "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": int(t0),
                                             "model": model, "choices": [{"index": 0, "delta": delta,
                                                                          "finish_reason": fin}],
                                             **({"choke": tr} if fin else {})}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(sse(), media_type="text/event-stream", headers=headers)
    return JSONResponse({"id": cid, "object": "chat.completion", "created": int(t0), "model": model,
                         "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                      "finish_reason": "stop"}], "choke": tr}, headers=headers)


@app.post("/choke/run")
def run(body: dict):
    """Console: stream one question through the layer as server-sent events. With an `answer`, only check it."""
    t0 = time.time()
    budget = requested_budget(body, "budget")
    try:
        strict = certification_required(body.get("require_certificate"))
    except ValueError as e:
        return JSONResponse({"error": {"message": str(e), "type": "invalid_request_error"}}, status_code=400)
    doc = " ".join(str(body.get("document", "")).split()[:MAX_DOC_WORDS])
    q = str(body.get("question", "")).strip()
    prompt = P.qa_prompt(q, [doc])

    def ev(kind, data):
        return f"data: {json.dumps({'type': kind, **data})}\n\n"

    def events():
        if body.get("answer") and not strict:
            ans = str(body["answer"]).strip()
            verdict = verify(prompt, ans)
            s = valid_score(verdict.score if isinstance(verdict, Verification) else verdict)
            sentences = verdict.sentences if isinstance(verdict, Verification) and s is not None else ()
            guard = make_guard(budget, [])
            tau = guard.taus[0] if guard.taus else None
            yield ev("checked", {"score": s, "threshold": tau,
                                 "accepted": s is not None and tau is not None and s < tau,
                                 "covered": False, "requested_budget": guard.requested_budget,
                                 "effective_budget": guard.budget, "sentences": sentences})
            return
        g = make_guard(budget, [{"role": "user", "content": prompt}])
        try:
            for kind, x in g.stream(prompt, first=body.get("model") or None, require_certificate=strict):
                if kind == "attempt":
                    yield ev("attempt", x)
                elif kind == "output":
                    yield ev("output", x)
                elif kind == "verdict":
                    yield ev("verdict", {"model": x.model, "score": x.score, "threshold": x.threshold,
                                         "accepted": x.accepted, "sentences": x.sentences})
                else:
                    tr = record("console", x, t0, q)
                    yield ev("result", {"trace": tr})
        except RuntimeError as e:
            yield ev("error", {"message": str(e)})

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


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
        if "heldout_pi" in b:   # Retrospective loop result; not the deployed proxy.
            out["outcome"].append({"policy": "archived-loop", "halluc": 100 * b["heldout_pi"], "coverage": 100 * b["heldout_coverage"]})
    return out


@app.get("/choke/traces")
def traces():
    with _trace_lock:
        return list(TRACES)


@app.get("/choke/config")
def config():
    return {"models": MODELS, "upstream": UPSTREAM, "key_set": bool(API_KEY), "default_budget": DEFAULT_BUDGET,
            "detector": DETECTOR, "certificate_available": False, "scope": "retrospective_evidence_only", "budgets": {b: {k: v for k, v in x.items()}
                                                                     for b, x in CAL["budgets"].items()},
            "adapted": ADAPTED, "drift": DRIFT}


def main() -> None:
    import uvicorn
    uvicorn.run(app, host=os.environ.get("CHOKE_HOST", "127.0.0.1"), port=int(os.environ.get("CHOKE_PORT", "8787")))


if __name__ == "__main__":
    main()
