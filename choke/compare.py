"""Live A/B comparison on one shared first candidate.

Both arms use the same provider, model, prompt, document and generation settings. Attempt 1 is generated once:
the baseline delivers it unchanged; CHOKE verifies it with LettuceDetect and, if the gate rejects it, restarts
generation up to the attempt cap, then abstains. Two retry strategies:
- "restart" (default; the calibrated policy of the papers): regenerate from the same prompt, no feedback.
- "repair" (optional): the retry prompt tells the model what failed (the sentences the verifier flagged, a wrong
  calculation, or a refusal); written-out calculations are checked exactly (choke/arith.py) and a wrong one is
  rejected; an answer saying part of the question is not in the document is released as partial, never as a full
  answer. A correct calculation never overrides the verifier: on live runs, correct arithmetic on the wrong formula
  ("600 - 140 = 460") passed that way. Repair is not covered by the archive calibration. On 50 seeded live runs
  (10 curated questions x 5 seeds, llama3.2:3b) repair lost two correct answers that restart shipped, so it is off
  by default.
Under both strategies an accepted answer that says part of the question is not in the document is released as
partial (status released_partial), not as a full answer.
Passing the gate means "the verifier found no sentence above the threshold"; it is not
a factual guarantee and not a statistical certificate for this generator.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx

from src.recovery import prompts as P
from src.recovery.ragtruth import is_refusal

from . import arith
from .providers import GenerationError, generate

ROOT = Path(__file__).resolve().parents[1]
CAL = json.loads((ROOT / "app" / "car.json").read_text(encoding="utf-8"))
MAX_CAP = 6
GROUNDED_SYSTEM = ("You answer questions using only the document the user provides. Answer briefly in one to three "
                   f"sentences. If the document does not contain the information needed, reply exactly: \"{P.REFUSAL}\"")
PROMPT_STYLES = {"grounded", "ragtruth"}
STRATEGIES = {"repair", "restart"}


def generator_messages(style: str, question: str, document: str) -> list:
    """What the generator sees. The verifier always reads RAGTruth's QA format (what LettuceDetect was trained on),
    which holds the same question and document."""
    if style == "ragtruth":
        return [{"role": "user", "content": P.qa_prompt(question, [document])}]
    return [{"role": "system", "content": GROUNDED_SYSTEM},
            {"role": "user", "content": f"Document:\n{document}\n\nQuestion: {question}"}]


@dataclass
class RunConfig:
    provider: str = "groq"
    model: str = ""
    temperature: float = 0.7
    top_p: float = 1.0
    max_tokens: int = 1024
    seed: int | None = None
    cap: int = 3
    budget: str = "0.2"                 # archived loop-level bar from app/car.json ...
    threshold: float | None = None      # ... or a custom bar (no calibration evidence at all)
    minicheck: bool = False
    gen_timeout: float = 120.0
    verify_timeout: float = 120.0
    prompt_style: str = "grounded"      # generator prompt: "grounded" (system + document) or "ragtruth"
    strategy: str = "restart"           # retry: "restart" (papers' loop) or "repair" (feedback + math check)

    def validate(self) -> "RunConfig":
        errs = []
        if not (0 <= self.temperature <= 2):
            errs.append("temperature must be in [0, 2]")
        if not (0 < self.top_p <= 1):
            errs.append("top_p must be in (0, 1]")
        if not (16 <= self.max_tokens <= 8192):
            errs.append("max_tokens must be in [16, 8192]")
        if not (1 <= self.cap <= MAX_CAP):
            errs.append(f"attempt cap must be in [1, {MAX_CAP}]")
        if self.threshold is None and self.budget not in CAL["budgets"]:
            errs.append(f"budget must be one of {sorted(CAL['budgets'])} or give a custom threshold")
        if self.threshold is not None and not (0 < self.threshold <= 1):
            errs.append("threshold must be in (0, 1]")
        if not (1 <= self.gen_timeout <= 600 and 1 <= self.verify_timeout <= 600):
            errs.append("timeouts must be in [1, 600] seconds")
        if self.prompt_style not in PROMPT_STYLES:
            errs.append(f"prompt_style must be one of {sorted(PROMPT_STYLES)}")
        if self.strategy not in STRATEGIES:
            errs.append(f"strategy must be one of {sorted(STRATEGIES)}")
        if errs:
            raise ValueError("; ".join(errs))
        return self


def threshold_provenance(cfg: RunConfig) -> dict:
    if cfg.threshold is not None:
        return {"threshold": cfg.threshold, "source": "custom (set in the request)", "calibrated": False,
                "note": "No calibration evidence exists for a custom threshold."}
    b = CAL["budgets"][cfg.budget]
    return {"threshold": b["taus"][0], "source": "app/car.json (scripts/74_car.py, loop-level bar)",
            "calibrated": True, "budget": float(cfg.budget), "delta": CAL["delta"],
            "archive": "RAGTruth test responses of six archive generators (450 sources, 2,675 responses), "
                       "human hallucination labels",
            "archive_delivered_risk": b["pi"], "archive_coverage": b["coverage"],
            "heldout_delivered_risk": b.get("heldout_pi"), "heldout_violation_rate": b.get("heldout_violation_rate"),
            "transfers_to_this_run": False,
            "note": "Measured on archived generators. It does not transfer to a new generator, live traffic, a "
                    "changed threshold or an adaptive policy; this run is not certified."
                    + (" The repair strategy (feedback, calculator check) is outside the calibrated "
                       "restart loop." if cfg.strategy == "repair" else "")}


NOT_IN_SOURCE = re.compile(
    r"(does not|doesn't|do not|don't) (explicitly )?(contain|include|provide|mention|give|say|specify|state)|"
    r"(not|isn't|is not) (explicitly )?(mentioned|provided|specified|stated|included|given)|no (specific )?(information|mention|amount|figure|number)|"
    r"(cannot|can't|unable to) (be )?(determine|answer|find|verify)", re.I)


def says_not_in_source(sentence: str) -> bool:
    """A sentence that only says 'the source doesn't say this' makes no claim, so it cannot hallucinate.
    Judged per sentence and only for short ones without a contrast, so claims next to it are still checked."""
    s = re.sub(r"^\W*(i['’]?m sorry|sorry|unfortunately)\W*(but\s+)?", "", sentence.strip().lower())
    return (bool(NOT_IN_SOURCE.search(s)) and len(s.split()) <= 30
            and not any(w in s for w in (" but ", "however", " although ", " though ")))


def is_non_answer(text: str) -> bool:
    """RAGTruth's refusal string, or an answer whose every sentence only says the source lacks the information.
    Rule-based classification of the response type (not a confidence score); such answers are never counted as
    substantive deliveries."""
    from src.recovery.ragtruth import sentence_spans
    sents = [text[a:b] for a, b in sentence_spans(text) if text[a:b].strip()]
    return is_refusal(text) or (bool(sents) and all(says_not_in_source(x) for x in sents))


def hedge(text: str) -> str | None:
    """First sentence saying the document lacks something, in an answer that also makes claims (a partial answer)."""
    from src.recovery.ragtruth import sentence_spans
    if is_non_answer(text):
        return None
    return next((text[a:b].strip() for a, b in sentence_spans(text) if NOT_IN_SOURCE.search(text[a:b])), None)


def repair_feedback(prev: dict, tau: float) -> str | None:
    """What the repair strategy tells the model about its previous attempt; None means plain restart."""
    d, refuse = prev["decision"], f'If the document does not contain the answer, reply exactly: "{P.REFUSAL}"'
    calc_rule = "If the answer needs a calculation, use only numbers from the document and write it out (e.g. 10 - 4 = 6)."
    if d == "arithmetic_error":
        wrong = "; ".join(f'{e["expression"]} (it equals {e["value"]:g})' for e in prev["calc"]["wrong"])
        return f"Your calculation is wrong: {wrong}. Recompute using only numbers from the document and answer again."
    if d == "rejected_unsupported":
        ok = {(c["start"], c["end"]) for c in (prev["calc"] or {}).get("sentences", []) if c["status"] == "ok"}
        bad = [x["text"] for x in prev["ver"]["sentences"] if x["risk"] >= tau and (x["start"], x["end"]) not in ok]
        return ("These sentences of your answer are not supported by the document:\n" + "\n".join(f"- {b}" for b in bad)
                + f"\nAnswer again using only facts stated in the document. {calc_rule} {refuse}")
    if d == "refusal":
        return ("You said the document does not contain the answer. Read it again. If the answer is stated in it or can "
                f"be calculated from numbers in it, give it. {calc_rule} {refuse}")
    return None


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def classify(gen, ver: dict | None, tau: float, calc: dict | None = None) -> str:
    """Why an attempt is or is not deliverable by CHOKE. Only 'accepted' is released."""
    if gen is None:
        return "inference_error"
    if not gen.text.strip():
        return "empty"
    if gen.finish_reason == "length":
        return "truncated"
    if is_non_answer(gen.text):
        return "refusal"
    if calc and calc["wrong"]:
        return "arithmetic_error"
    if ver is None or ver.get("error"):
        return "verifier_error"
    if not ver["complete"] or ver["score"] is None:
        return "verifier_incomplete"
    return "accepted" if ver["score"] < tau else "rejected_unsupported"


def baseline_status(gen) -> str:
    """The baseline delivers attempt 1 unchanged; only a complete, non-refusal answer counts as substantive."""
    if gen is None:
        return "inference_error"
    if not gen.text.strip():
        return "delivered_empty"
    if gen.finish_reason == "length":
        return "delivered_truncated"
    if is_non_answer(gen.text):
        return "delivered_refusal"
    return "delivered_unchecked"


async def run_comparison(cfg: RunConfig, provider, verifiers, document: str, question: str,
                         cancel: asyncio.Event | None = None, client: httpx.AsyncClient | None = None):
    """Async generator of events (dicts). verifiers: object with .get(name) returning a loaded verifier."""
    cfg.validate()
    cancel = cancel or asyncio.Event()
    prov = threshold_provenance(cfg)
    tau = prov["threshold"]
    prompt = P.qa_prompt(question, [document])          # verifier input
    messages = generator_messages(cfg.prompt_style, question, document)
    t_start, seq = time.perf_counter(), 0
    own_client = client is None
    client = client or httpx.AsyncClient()

    def ev(kind: str, lane: str, **data) -> dict:
        nonlocal seq
        seq += 1
        return {"seq": seq, "type": kind, "lane": lane, "ts": now_iso(),
                "t_ms": int((time.perf_counter() - t_start) * 1000), **data}

    async def cancellable(coro):
        task, stop = asyncio.ensure_future(coro), asyncio.ensure_future(cancel.wait())
        done, _ = await asyncio.wait({task, stop}, return_when=asyncio.FIRST_COMPLETED)
        if task not in done:
            task.cancel()
            raise asyncio.CancelledError
        stop.cancel()
        return task.result()

    attempts, baseline, prev = [], None, None
    repair = cfg.strategy == "repair"
    try:
        yield ev("run_started", "shared", config=asdict(cfg), provider=provider.public(), threshold=prov,
                 generator_messages=messages,
                 verifier_input="RAGTruth QA instruction + document (src/recovery/prompts.qa_prompt) and the answer")
        for k in range(1, cfg.cap + 1):
            if cancel.is_set():
                raise asyncio.CancelledError
            lane = "shared" if k == 1 else "choke"
            seed = None if cfg.seed is None else cfg.seed + k - 1
            feedback = repair_feedback(prev, tau) if repair and prev and prev["text"] else None
            msgs = messages + [{"role": "assistant", "content": prev["text"]}, {"role": "user", "content": feedback}] \
                if feedback else messages
            yield ev("generation_started", lane, attempt=k, model=cfg.model, seed=seed, feedback=feedback,
                     strategy="initial candidate" if k == 1 else "repair with feedback" if feedback
                     else "restart from the same prompt")
            gen, err = None, None
            try:
                gen = await cancellable(generate(client, provider, cfg.model, msgs, temperature=cfg.temperature,
                                                 top_p=cfg.top_p, max_tokens=cfg.max_tokens, seed=seed,
                                                 timeout=cfg.gen_timeout))
                yield ev("generation_completed", lane, attempt=k, text=gen.text, model=cfg.model,
                         served_model=gen.model, finish_reason=gen.finish_reason, prompt_tokens=gen.prompt_tokens,
                         completion_tokens=gen.completion_tokens, latency_ms=gen.latency_ms)
            except GenerationError as e:
                err = str(e)
                yield ev("generation_failed", lane, attempt=k, model=cfg.model, error=err)

            if k == 1:   # the baseline is released now, unchanged, whatever CHOKE does next
                baseline = {"status": baseline_status(gen), "text": gen.text if gen else None,
                            "error": err, "tokens": _tok(gen), "latency_ms": gen.latency_ms if gen else None}
                yield ev("baseline_released", "baseline", **baseline)

            ver, mc = None, None
            pre = classify(gen, {"complete": True, "score": 0.0}, tau) if gen else "inference_error"
            if pre == "accepted":     # only substantive, complete answers go to the verifier
                yield ev("verification_started", lane, attempt=k, verifier="lettucedetect")
                try:
                    v = await cancellable(asyncio.to_thread(verifiers.get, "lettucedetect"))
                    ver = await cancellable(asyncio.wait_for(
                        asyncio.to_thread(v.check, prompt, document, gen.text), cfg.verify_timeout))
                except asyncio.TimeoutError:
                    ver = {"error": f"verifier timed out after {cfg.verify_timeout:.0f}s"}
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # noqa: BLE001 - a verifier failure blocks release, never passes it
                    ver = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                yield ev("verification_completed", lane, attempt=k, threshold=tau, **ver)
                if cfg.minicheck:
                    try:
                        m = await cancellable(asyncio.to_thread(verifiers.get, "minicheck"))
                        mc = await cancellable(asyncio.wait_for(
                            asyncio.to_thread(m.check, prompt, document, gen.text), cfg.verify_timeout))
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:  # noqa: BLE001
                        mc = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                    yield ev("comparison_verifier", lane, attempt=k, used_for_gate=False, **mc)

            calc = None
            if repair and pre == "accepted":
                from src.recovery.ragtruth import sentence_spans
                calc = arith.check(document, gen.text, sentence_spans(gen.text))
                if any(c["status"] for c in calc["sentences"]):
                    yield ev("calculator_checked", lane, attempt=k, **calc)
            decision = classify(gen, ver, tau, calc)
            gap = hedge(gen.text) if decision == "accepted" else None
            prev = {"decision": decision, "text": gen.text if gen else None, "ver": ver, "calc": calc}
            attempts.append({"attempt": k, "decision": decision, "text": gen.text if gen else None,
                             "score": (ver or {}).get("score"), "tokens": _tok(gen),
                             "latency_ms": gen.latency_ms if gen else None,
                             "verifier_latency_ms": (ver or {}).get("latency_ms"), "error": err})
            if decision == "accepted":
                yield ev("gate_passed", "choke", attempt=k, score=ver["score"], threshold=tau)
                yield ev("choke_released", "choke", status="released_partial" if gap else "released_gate_passed",
                         attempt=k, text=gen.text, gap=gap, **_totals(attempts, t_start))
                return
            yield ev("rejected", "choke", attempt=k, reason=decision, score=(ver or {}).get("score"), threshold=tau)
            if k < cfg.cap:
                yield ev("retry", "choke", next_attempt=k + 1, strategy="repair with feedback"
                         if repair and repair_feedback(prev, tau) else "restart from the same prompt")
        status = "inference_error" if all(a["decision"] == "inference_error" for a in attempts) else "abstained"
        yield ev("abstained" if status == "abstained" else "choke_failed", "choke", status=status,
                 reasons=[a["decision"] for a in attempts], **_totals(attempts, t_start))
    except asyncio.CancelledError:
        yield ev("cancelled", "shared", baseline_released=baseline is not None, attempts_done=len(attempts))
    finally:
        if own_client:
            await client.aclose()


def _tok(gen) -> dict:
    return {"prompt": gen.prompt_tokens, "completion": gen.completion_tokens} if gen else {"prompt": None, "completion": None}


def _totals(attempts: list, t_start: float) -> dict:
    def s(key):
        vals = [a["tokens"][key] for a in attempts if a["tokens"][key] is not None]
        return sum(vals) if vals else None
    return {"attempts_used": len(attempts), "prompt_tokens": s("prompt"), "completion_tokens": s("completion"),
            "generation_ms": sum(a["latency_ms"] or 0 for a in attempts),
            "verifier_ms": sum(a["verifier_latency_ms"] or 0 for a in attempts),
            "wall_ms": int((time.perf_counter() - t_start) * 1000)}
