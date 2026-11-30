"""The runtime layer: wrap any generate/verify retry loop with a loop-level threshold (calibrated on what the loop
delivers), abstention and a certificate. The certificate covers the delivered answer's risk only when the retry
order is drawn as in calibration (scripts/74_car.py: a uniformly random ordered choice of models); a caller-chosen
first model or the decorrelated fallback order are supported but flagged as outside the certificate."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import risk


@dataclass
class Attempt:
    model: str
    output: str
    score: float          # verifier risk score, higher = more likely wrong
    threshold: float
    accepted: bool


@dataclass
class Result:
    output: str | None
    status: str           # "certified" or "abstained"
    attempts: list = field(default_factory=list)
    certificate: dict = field(default_factory=dict)


class Guard:
    """models: name -> callable(prompt) -> text, in order of preference.
    verify: callable(prompt, text) -> risk score in [0, 1].
    calibration: dict or path to the JSON written by scripts/74_car.py (one loop-level bar per budget,
    stored as a per-attempt list; per-attempt bars also work).
    order: "calibrated" (default; uniformly random model order, as calibration) or "decorrelated" (the fallback least
    correlated with what failed; not the calibrated policy, so the certificate says so)."""

    def __init__(self, models: dict, verify: Callable, calibration, budget: float = 0.15, order: str = "calibrated",
                 seed: int | None = None):
        assert order in ("calibrated", "decorrelated"), order
        cal = json.loads(Path(calibration).read_text(encoding="utf-8")) if isinstance(calibration, (str, Path)) else calibration
        b = cal["budgets"][str(budget)]
        self.models, self.verify, self.budget, self.delta = models, verify, budget, cal["delta"]
        self.taus = list(b["taus"])
        self.corr = cal.get("corr", {})
        self.cal = cal
        self.order, self.rng, self.adapted = order, np.random.default_rng(seed), False

    def adapt(self, unlabeled_scores, seed: int = 0) -> float:
        """Label-free bar for a new generator from its verifier scores alone (law-based shift estimate), applied as
        the single bar at every attempt. A heuristic: the loop-level certificate does not cover it (flagged)."""
        src = np.asarray(self.cal["calibration_scores"])
        t = risk.law_threshold(src[:, 0], src[:, 1].astype(int), np.asarray(unlabeled_scores, float),
                               self.budget, np.random.default_rng(seed), self.delta)
        self.taus = [t] * len(self.taus)          # one bar for the whole loop, as calibrated
        self.adapted = True
        return t

    def _next(self, tried: list, first: str | None = None) -> str:
        left = [m for m in self.models if m not in tried]
        if not tried and first in left:
            return first
        if self.order == "calibrated":
            return left[self.rng.integers(len(left))]
        if not tried:
            return left[0]
        # failures are decided by the question, so the fallback least correlated with what already failed wins;
        # without measured correlation, a different model family is the proxy (65% vs 41% on RAGTruth)
        fam = lambda m: m.split("/")[-1].split("-")[0].lower()  # noqa: E731
        return min(left, key=lambda m: (max(self.corr.get(t, {}).get(m, 0.0) for t in tried),
                                        any(fam(m) == fam(t) for t in tried)))

    def stream(self, prompt: str, first: str | None = None):
        """Yields ("attempt", {k, model, threshold}), ("output", {k, text}), ("verdict", Attempt), and finally
        ("result", Result). `first` picks the model that answers first."""
        tried, log = [], []
        for k in range(min(len(self.taus), len(self.models))):
            name = self._next(tried, first)
            tau = self.taus[k]
            yield "attempt", {"k": k + 1, "model": name, "threshold": tau}
            out = self.models[name](prompt)
            yield "output", {"k": k + 1, "text": out}
            s = float(self.verify(prompt, out))
            log.append(Attempt(name, out, s, tau, s < tau))
            tried.append(name)
            yield "verdict", log[-1]
            if s < tau:
                covered = self.order == "calibrated" and first is None and not self.adapted
                yield "result", Result(out, "certified", log, {
                    "budget": self.budget, "confidence": 1 - self.delta, "attempt": k + 1, "threshold": tau,
                    "covered": covered,
                    "claim": (f"P(the guard delivers a wrong answer | it delivers) <= {self.budget} at "
                              f"{1 - self.delta:.0%} confidence, over traffic like the calibration data. This bounds "
                              "the delivered-answer rate of the loop, not the risk given delivery at this attempt."
                              + ("" if covered else " Not covered here: the retry order or bar differs from the "
                                 "calibrated policy (caller-chosen first model, decorrelated order or adapt())."))})
                return
        yield "result", Result(None, "abstained", log, {"budget": self.budget,
                                                        "reason": "no attempt met its threshold"})

    def run(self, prompt: str, first: str | None = None) -> Result:
        for kind, ev in self.stream(prompt, first):
            if kind == "result":
                return ev
