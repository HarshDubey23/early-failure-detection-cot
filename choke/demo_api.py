"""HTTP API of the live demo: health, A/B comparison over server-sent events, history, labels, exports,
archived/live benchmark, theory calculators and research provenance. Mounted by choke.server."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import threading
from dataclasses import fields
from pathlib import Path

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from . import benchmark as B
from . import chokebench as CB
from . import theory as T
from .compare import CAL, MAX_CAP, RunConfig, run_comparison
from .providers import check, default_providers
from .store import Store
from .verifiers import Registry

ROOT = Path(__file__).resolve().parents[1]
CURATED = json.loads((Path(__file__).parent / "assets" / "curated_questions.json").read_text(encoding="utf-8"))
MAX_DOC_CHARS, MAX_Q_CHARS = 30000, 2000

router = APIRouter(prefix="/api")
# Public deployment (e.g. a Hugging Face Space): visitors cannot list other visitors' runs or start batches
# that spend the provider budget, and at most MAX_ACTIVE comparisons run at once.
PUBLIC = os.environ.get("CHOKE_PUBLIC") == "1"
MAX_ACTIVE = int(os.environ.get("CHOKE_MAX_ACTIVE", "2"))


def private_only():
    if PUBLIC:
        raise HTTPException(403, "disabled on the public demo: run CHOKE locally to see history and batches")


class State:
    def __init__(self):
        self.providers = default_providers()
        self.verifiers = Registry()
        db = os.environ.get("CHOKE_DB", str(ROOT / "var" / "choke_runs.sqlite"))
        Path(db).parent.mkdir(parents=True, exist_ok=True)
        self.store = Store(db)
        self.db_path = db
        self.cancels: dict[str, asyncio.Event] = {}
        self.batches: dict[str, asyncio.Task] = {}
        self.active = 0


S = State()


def startup() -> None:
    """Model availability checks and verifier warmup, in the background so the server answers at once."""
    def work():
        for p in list(S.providers.values()):
            check(p)
        if os.environ.get("CHOKE_SKIP_WARMUP") != "1":
            from .verifiers import MINICHECK_ID, cached
            for name in ("lettucedetect",) + (("minicheck",) if cached(MINICHECK_ID) else ()):
                try:
                    S.verifiers.get(name)
                except Exception:  # noqa: BLE001 - state is reported by /api/health
                    pass
    threading.Thread(target=work, daemon=True).start()


@router.get("/health")
def health():
    v = S.verifiers.state()
    ok = v["lettucedetect"]["state"] == "ready" and any(p.status == "ok" for p in S.providers.values())
    return {"ok": ok, "providers": [p.public() for p in S.providers.values()], "verifiers": v,
            "database": S.db_path, "git": _git_rev()}


@router.get("/health/live")
def live():
    return {"ok": True}


@router.post("/providers/refresh")
def refresh():
    for p in list(S.providers.values()):
        check(p)
    return [p.public() for p in S.providers.values()]


@router.get("/config")
def config():
    return {"budgets": {b: {"threshold": x["taus"][0], "archive_delivered_risk": x["pi"],
                            "archive_coverage": x["coverage"], "heldout_delivered_risk": x.get("heldout_pi"),
                            "heldout_violation_rate": x.get("heldout_violation_rate")}
                        for b, x in CAL["budgets"].items()},
            "delta": CAL["delta"], "max_cap": MAX_CAP, "defaults": RunConfig().__dict__,
            "calibration_source": "app/car.json (scripts/74_car.py)", "public": PUBLIC}


@router.get("/curated")
def curated():
    return CURATED


def _parse(body: dict) -> tuple:
    if not isinstance(body, dict):
        raise HTTPException(422, "body must be a JSON object")
    doc, q = str(body.get("document") or "").strip(), str(body.get("question") or "").strip()
    ref = str(body.get("reference") or "").strip()
    errs = []
    if not doc:
        errs.append("document is required")
    if len(doc) > MAX_DOC_CHARS:
        errs.append(f"document is longer than {MAX_DOC_CHARS} characters")
    if not q:
        errs.append("question is required")
    if len(q) > MAX_Q_CHARS:
        errs.append(f"question is longer than {MAX_Q_CHARS} characters")
    c = body.get("config") or {}
    known = {f.name for f in fields(RunConfig)}
    if not isinstance(c, dict) or set(c) - known:
        errs.append(f"unknown config keys: {sorted(set(c) - known) if isinstance(c, dict) else c}")
        c = {}
    try:
        cfg = RunConfig(**c)
        for f in fields(RunConfig):          # coerce JSON numbers/strings to the declared types
            v = getattr(cfg, f.name)
            if v is not None and f.name in ("temperature", "top_p", "gen_timeout", "verify_timeout", "threshold"):
                setattr(cfg, f.name, float(v))
            if v is not None and f.name in ("max_tokens", "cap", "seed"):
                setattr(cfg, f.name, int(v))
        cfg.budget, cfg.minicheck = str(cfg.budget), bool(cfg.minicheck)
        p = S.providers.get(cfg.provider)
        if not p:
            errs.append(f"unknown provider {cfg.provider!r}; choose from {sorted(S.providers)}")
        else:
            cfg.model = (cfg.model or p.default_model).strip()
        cfg.validate()
    except (TypeError, ValueError) as e:
        errs.append(str(e))
    if errs:
        raise HTTPException(422, "; ".join(errs))
    return cfg, doc, q, ref


async def _execute(cfg, doc, q, ref, rid, cancel, request: Request | None = None):
    """Runs one comparison, persisting every event; yields the events."""
    try:
        async with httpx.AsyncClient() as client:
            async for e in run_comparison(cfg, S.providers[cfg.provider], S.verifiers, doc, q, cancel, client):
                S.store.add_event(rid, e)
                yield e
                if request is not None and await request.is_disconnected():
                    cancel.set()
    except Exception as e:  # noqa: BLE001 - recorded and reported, never swallowed
        err = {"seq": 10**6, "type": "error", "lane": "shared", "ts": "", "t_ms": 0,
               "message": f"{type(e).__name__}: {str(e)[:300]}"}
        S.store.add_event(rid, err)
        yield err
    finally:
        S.store.finish_if_running(rid, "cancelled" if cancel.is_set() else "error")
        S.cancels.pop(rid, None)


@router.post("/compare")
async def compare(body: dict, request: Request):
    cfg, doc, q, ref = _parse(body)
    if PUBLIC and S.active >= MAX_ACTIVE:
        raise HTTPException(429, "the public demo is busy with other runs; try again in a few seconds")
    rid = S.store.create_run(cfg.__dict__, q, doc, ref, curated_id=body.get("curated_id"))
    cancel = S.cancels.setdefault(rid, asyncio.Event())

    async def sse():
        S.active += 1
        try:
            yield f"data: {json.dumps({'type': 'run_created', 'run_id': rid})}\n\n"
            async for e in _execute(cfg, doc, q, ref, rid, cancel, request):
                yield f"data: {json.dumps(e, default=str)}\n\n"
        finally:
            S.active -= 1

    return StreamingResponse(sse(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Run-Id": rid})


@router.post("/runs/{rid}/cancel")
def cancel(rid: str):
    ev = S.cancels.get(rid)
    if not ev:
        raise HTTPException(404, "no running comparison with this id")
    ev.set()
    return {"cancelled": rid}


@router.get("/runs", dependencies=[Depends(private_only)])
def runs(limit: int = 200, batch_id: str | None = None):
    return S.store.runs(max(1, min(limit, 1000)), batch_id)


@router.get("/runs.csv", response_class=PlainTextResponse, dependencies=[Depends(private_only)])
def runs_csv(batch_id: str | None = None):
    return PlainTextResponse(S.store.runs_csv(batch_id), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=choke_runs.csv"})


@router.get("/runs.json", dependencies=[Depends(private_only)])
def runs_json(batch_id: str | None = None):
    return JSONResponse(S.store.runs(100000, batch_id),
                        headers={"Content-Disposition": "attachment; filename=choke_runs.json"})


@router.get("/runs/{rid}")
def run(rid: str):
    r = S.store.run(rid)
    if not r:
        raise HTTPException(404, "run not found")
    return r


@router.get("/runs/{rid}/trace.json")
def trace(rid: str):
    r = run(rid)
    return JSONResponse(r, headers={"Content-Disposition": f"attachment; filename=choke_trace_{rid}.json"})


@router.post("/runs/{rid}/label")
def label(rid: str, body: dict):
    try:
        ok = S.store.label(rid, body.get("baseline"), body.get("choke"), str(body.get("note") or ""))
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    if not ok:
        raise HTTPException(404, "run not found")
    return S.store.run(rid)


@router.post("/explain")
async def explain(body: dict):
    """Evidence for one answer sentence: the source sentences MiniCheck scores as supporting it."""
    doc, claim = str(body.get("document") or "").strip(), str(body.get("sentence") or "").strip()
    if not doc or not claim or len(doc) > MAX_DOC_CHARS or len(claim) > 2000:
        raise HTTPException(422, "document and sentence are required (document up to 30,000 characters)")
    try:
        mc = await asyncio.to_thread(S.verifiers.get, "minicheck")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"MiniCheck is not available: run scripts/download_verifiers.py --minicheck ({e})") from e
    return await asyncio.to_thread(mc.explain, doc, claim)


MAX_UPLOAD = 10 * 2**20


@router.post("/extract")
async def extract(request: Request):
    """Text from an uploaded .txt/.md (UTF-8) or .pdf file, sent as the raw request body."""
    data = await request.body()
    if not data:
        raise HTTPException(422, "empty file")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "file larger than 10 MB")
    kind = request.headers.get("content-type", "").split(";")[0].strip()
    if kind == "application/pdf" or data[:5] == b"%PDF-":
        try:
            import fitz
            with fitz.open(stream=data, filetype="pdf") as pdf:
                text, pages = "\n".join(page.get_text() for page in pdf), pdf.page_count
        except Exception as e:  # noqa: BLE001
            raise HTTPException(422, f"could not read this PDF: {type(e).__name__}") from e
    else:
        try:
            text, pages = data.decode("utf-8"), None
        except UnicodeDecodeError as e:
            raise HTTPException(415, "only UTF-8 text, Markdown or PDF files are supported") from e
    text = " ".join(text.split()) if pages else text.strip()
    return {"text": text[:MAX_DOC_CHARS], "chars": len(text), "pages": pages, "truncated": len(text) > MAX_DOC_CHARS}


# ---------- benchmark ----------

@router.get("/benchmark/archive")
def archive(detector: str = "lettucedetect", budget: str | None = "0.2", threshold: float | None = None,
            cap: int = 3):
    if detector not in B.ARCHIVES:
        raise HTTPException(422, f"detector must be one of {sorted(B.ARCHIVES)}")
    if not 1 <= cap <= MAX_CAP:
        raise HTTPException(422, f"cap must be in [1, {MAX_CAP}]")
    if threshold is None:
        if budget not in CAL["budgets"]:
            raise HTTPException(422, f"budget must be one of {sorted(CAL['budgets'])}")
        threshold = CAL["budgets"][budget]["taus"][0]
    if not 0 < threshold <= 1:
        raise HTTPException(422, "threshold must be in (0, 1]")
    out = B.archive_replay(detector, threshold, cap, n_boot=400)
    if detector == "minicheck" and budget:
        out["notes"].append("The app/car.json bars were calibrated for LettuceDetect scores, not MiniCheck's.")
    return out


@router.post("/benchmark/live", dependencies=[Depends(private_only)])
async def start_live(body: dict):
    c = body.get("config") or {}
    ids = body.get("ids") or [x["id"] for x in CURATED["items"]]
    items = [x for x in CURATED["items"] if x["id"] in ids]
    if not items:
        raise HTTPException(422, "no curated items selected")
    cfg = _parse({"document": items[0]["document"], "question": items[0]["question"], "config": c})[0]
    bid = S.store.create_batch("live", {"config": cfg.__dict__, "ids": [x["id"] for x in items]})
    cancel = asyncio.Event()
    S.cancels[bid] = cancel

    async def work():
        status = "completed"
        try:
            for it in items:
                if cancel.is_set():
                    status = "cancelled"
                    break
                rid = S.store.create_run(cfg.__dict__, it["question"], it["document"], it["reference"], bid, it["id"])
                S.cancels[rid] = cancel
                async for _ in _execute(cfg, it["document"], it["question"], it["reference"], rid, cancel):
                    pass
        except Exception:  # noqa: BLE001
            status = "error"
        finally:
            S.store.finish_batch(bid, status, B.live_summary(S.store.runs(100000, bid)))
            S.cancels.pop(bid, None)
    S.batches[bid] = asyncio.create_task(work())
    return {"batch_id": bid, "items": len(items)}


@router.post("/batches/{bid}/cancel", dependencies=[Depends(private_only)])
def cancel_batch(bid: str):
    return cancel(bid)


@router.get("/batches", dependencies=[Depends(private_only)])
def batches():
    return S.store.batches()


@router.get("/batches/{bid}", dependencies=[Depends(private_only)])
def batch(bid: str):
    b = next((x for x in S.store.batches() if x["id"] == bid), None)
    if not b:
        raise HTTPException(404, "batch not found")
    rs = S.store.runs(100000, bid)
    return {**b, "summary": B.live_summary(rs), "runs": rs}


@router.get("/benchmark/live/summary")
def live_all():
    return B.live_summary(S.store.runs(100000))


# ---------- theory ----------

@router.get("/chokebench")
def chokebench():
    """ChokeBench v1: open failed traces with per-prefix success rates, and the paper-protocol localiser table."""
    tr = CB.traces()
    return {"traces": tr, "localisers": CB.summary(), "n_open": len(tr),
            "source": "results/chokebench (= huggingface.co/datasets/Harsharhs/ChokeBench)"}


@router.post("/theory/audit")
def theory_audit(body: dict):
    try:
        return T.audit(int(body["errors"]), int(body["n"]), float(body["target"]), float(body.get("alpha", 0.025)))
    except (KeyError, TypeError, ValueError) as e:
        raise HTTPException(422, f"need integers errors, n and numbers target (and alpha): {e}") from e


@router.post("/theory/nesting")
def theory_nesting(body: dict):
    try:
        c1, r1, ck = float(body["c1"]), float(body["r1"]), float(body["ck"])
    except (KeyError, TypeError, ValueError) as e:
        raise HTTPException(422, "need numbers c1, r1, ck") from e
    if not (0 < c1 <= ck <= 1 and 0 <= r1 <= 1):
        raise HTTPException(422, "need 0 < c1 <= ck <= 1 and 0 <= r1 <= 1 (nesting: first deliveries are a subset)")
    lo, hi = T.nesting_bounds(c1, r1, ck)
    return {"lower": lo, "upper": hi, "kind": "identification interval (nesting only, no sampling error)"}


@router.get("/theory/paired")
def theory_paired(batch_id: str | None = None):
    """Paired-policy identification from human-labelled live runs (first candidate shared by both arms)."""
    bad = ("incorrect", "unsupported")
    recs = []
    for r in S.store.runs(100000, batch_id):
        if not (r["label_baseline"] and r["label_choke"] and r["choke_status"]):
            continue
        first_ok = r["choke_status"] == "released_gate_passed" and r["attempts_used"] == 1
        recs.append({"first_delivered": first_ok, "first_wrong": first_ok and r["label_baseline"] in bad,
                     "capped_delivered": r["choke_status"] == "released_gate_passed",
                     "capped_wrong": r["label_choke"] in bad})
    if not recs:
        return {"n_sources": 0, "note": "label some completed live runs first"}
    out = T.paired_identification(recs)
    out["note"] = ("Point identification for these labelled runs only; no population claim. Live restarts are fresh "
                   "samples, so the fixed-pool assumption holds for the run's own candidates, not for a calibration "
                   "archive.")
    return out


# ---------- provenance ----------

ARTIFACTS = ["results/chokebench/chokebench_v1.jsonl", "results/chokebench/summary.csv", "app/car.json", "app/calibration.json", "results/riskcontrol/scores.csv",
             "results/riskcontrol/scores_minicheck.csv", "results/guarded_chain/summary.csv",
             "results/inflation/summary.json", "results/car/summary.md",
             "research/retry-label-budget/out/summary.json", "paper/main.pdf", "paper2/main.pdf", "paper3/main.pdf"]


def _git_rev(path: str | None = None) -> str | None:
    try:
        args = ["git", "log", "-1", "--format=%h %cs"] + (["--", path] if path else [])
        return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


@router.get("/evidence")
def evidence():
    arts = []
    for a in ARTIFACTS:
        p = ROOT / a
        if p.exists():
            arts.append({"path": a, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()[:16],
                         "last_commit": _git_rev(a), "bytes": p.stat().st_size})
    import pandas as pd
    gc = pd.read_csv(ROOT / "results" / "guarded_chain" / "summary.csv").to_dict("records")
    infl = json.loads((ROOT / "results" / "inflation" / "summary.json").read_text(encoding="utf-8"))
    return {"artifacts": arts, "guarded_chain": gc, "inflation": infl,
            "calibration": config()["budgets"], "delta": CAL["delta"],
            "scope": ["Archived results describe the archived generators, prompts, verifier and labels.",
                      "They do not transfer automatically to a new generator, live traffic, a changed threshold or "
                      "an adaptive policy.",
                      "A passed verifier gate is not a factual guarantee or a statistical certificate."]}
