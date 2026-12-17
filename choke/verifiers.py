"""Real verifier inference for the live demo: the repository's LettuceDetect ModernBERT detector (the gate) and,
optionally, MiniCheck-RoBERTa-Large (scripts/73, comparison only). Scores come only from model inference; when a
verifier cannot score the whole answer against the whole source, the result is marked incomplete, never zeroed."""
from __future__ import annotations

import importlib.util
import json
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LETTUCE_ID = json.loads((ROOT / "app" / "calibration.json").read_text(encoding="utf-8"))["detector"]
MINICHECK_ID = "lytang/MiniCheck-RoBERTa-Large"


def _minicheck_module():
    spec = importlib.util.spec_from_file_location("score_minicheck", ROOT / "scripts" / "73_score_minicheck.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Lettuce:
    name, model_id = "lettucedetect", LETTUCE_ID

    def __init__(self, device: str = "cpu"):
        from src.recovery.engine import LettuceDetector
        self.det = LettuceDetector(LETTUCE_ID, device=device, batch_size=1)
        self.lock = threading.Lock()

    def check(self, prompt: str, document: str, answer: str) -> dict:
        from src.recovery.ragtruth import sentence_spans
        t0 = time.perf_counter()
        n_tok = len(self.det.tok(prompt, answer)["input_ids"])
        with self.lock:
            r = self.det.score(prompt, answer)
        spans = sentence_spans(answer)
        sents = [{"start": a, "end": b, "text": answer[a:b].strip(), "risk": float(s)}
                 for (a, b), s in zip(spans, r["sent_scores"]) if answer[a:b].strip()]
        reasons = []
        if n_tok > self.det.max_length:
            reasons.append(f"source+answer is {n_tok} tokens; the detector reads {self.det.max_length}, "
                           "so part of the source was not seen")
        if not r.get("score_complete"):
            reasons.append("not every answer character was covered by a scored token")
        if len(r["sent_scores"]) != len(spans):
            reasons.append("sentence/score count mismatch")
        complete = not reasons and bool(sents)
        return {"verifier": self.name, "model_id": self.model_id, "complete": complete,
                "incomplete_reason": "; ".join(reasons) or (None if sents else "no sentences"),
                "score": max(s["risk"] for s in sents) if sents else None, "sentences": sents,
                "input_tokens": n_tok, "latency_ms": int((time.perf_counter() - t0) * 1000)}


class MiniCheck:
    name, model_id = "minicheck", MINICHECK_ID

    def __init__(self):
        mod = _minicheck_module()
        self.mc, self.chunks = mod.MiniCheck(), mod.chunks
        self.lock = threading.Lock()

    def check(self, prompt: str, document: str, answer: str) -> dict:
        """Same procedure as scripts/73: per sentence, highest P(supported) over 300-word chunks; risk = 1 - that.
        Sentences under three words carry no claim there and are reported unscored."""
        from src.recovery.ragtruth import sentence_spans
        t0 = time.perf_counter()
        spans = [(a, b) for a, b in sentence_spans(answer) if answer[a:b].strip()]
        claims = [(a, b) for a, b in spans if len(answer[a:b].split()) >= 3]
        ch = self.chunks(document)
        with self.lock:
            p = self.mc.support([(c, answer[a:b].strip()) for a, b in claims for c in ch]) if claims else []
        risk = {ab: 1 - max(p[i * len(ch):(i + 1) * len(ch)]) for i, ab in enumerate(claims)}
        sents = [{"start": a, "end": b, "text": answer[a:b].strip(), "risk": risk.get((a, b))} for a, b in spans]
        scored = [s["risk"] for s in sents if s["risk"] is not None]
        return {"verifier": self.name, "model_id": self.model_id, "complete": bool(scored),
                "incomplete_reason": None if scored else "no sentence of three or more words",
                "score": max(scored) if scored else None, "sentences": sents,
                "latency_ms": int((time.perf_counter() - t0) * 1000)}


    def explain(self, document: str, claim: str, top: int = 3) -> dict:
        """Which source sentences support one answer sentence: P(supported) for every document sentence (MiniCheck),
        plus the whole-document support the gate-comparison uses. A claim that needs several source sentences
        together can score low on every single sentence; the whole-document number covers that case."""
        from src.recovery.ragtruth import sentence_spans
        t0 = time.perf_counter()
        spans = [(a, b) for a, b in sentence_spans(document) if document[a:b].strip()][:300]
        ch = self.chunks(document)
        with self.lock:
            per = self.mc.support([(document[a:b].strip(), claim) for a, b in spans]) if spans else []
            whole = max(self.mc.support([(c, claim) for c in ch])) if ch else None
        ranked = sorted(zip(spans, per), key=lambda x: -x[1])[:top]
        return {"claim": claim, "verifier": self.name, "model_id": self.model_id, "document_support": whole,
                "matches": [{"start": a, "end": b, "text": document[a:b].strip(), "support": p} for (a, b), p in ranked],
                "sentences_scored": len(spans), "latency_ms": int((time.perf_counter() - t0) * 1000)}


def cached(model_id: str) -> bool:
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(model_id, local_files_only=True)
        return True
    except Exception:  # noqa: BLE001 - not cached or hub library missing
        return False


class Registry:
    """Loads each verifier once, in the background at startup (warmup), and reports its state."""

    def __init__(self):
        self._v, self._state, self._lock = {}, {"lettucedetect": "not_loaded", "minicheck": "not_loaded"}, threading.Lock()

    def state(self) -> dict:
        return {"lettucedetect": {"model_id": LETTUCE_ID, "state": self._state["lettucedetect"]},
                "minicheck": {"model_id": MINICHECK_ID, "state": self._state["minicheck"]}}

    def get(self, name: str):
        with self._lock:
            if name not in self._v:
                self._state[name] = "loading"
                try:
                    v = Lettuce() if name == "lettucedetect" else MiniCheck()
                    if name == "lettucedetect":   # warm the kernels so the first live check is not slow
                        v.check("passage 1: warmup.", "warmup.", "Warmup sentence.")
                    self._v[name] = v
                    self._state[name] = "ready"
                except Exception as e:  # noqa: BLE001 - surfaced in /api/health, never hidden
                    self._state[name] = f"error: {type(e).__name__}: {str(e)[:200]}"
                    raise
            return self._v[name]
