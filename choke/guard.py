"""Heuristic runtime screening with thresholds from retrospective replay.

The archived stage-74 thresholds are not a certificate for live traffic, even
if the runtime randomizes model order in the same way.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import risk


@dataclass(frozen=True)
class Verification:
    """A score and optional evidence from this exact prompt/answer verification."""
    score: float
    sentences: tuple[tuple[str, float], ...] = ()


@dataclass
class Attempt:
    model: str
    output: str
    score: float | None   # absent when a usable verifier score was unavailable
    threshold: float
    accepted: bool
    sentences: tuple[tuple[str, float], ...] = ()


@dataclass
class Result:
    output: str | None
    status: str           # "accepted_uncertified" or "abstained"
    attempts: list = field(default_factory=list)
    certificate: dict = field(default_factory=dict)


def valid_score(value) -> float | None:
    """Return only finite scalar scores in the verifier's declared range."""
    if isinstance(value, (str, bytes, bool, np.bool_)) or not np.isscalar(value):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) and 0 <= value <= 1 else None


class Guard:
    """models: name -> callable(prompt) -> text, in order of preference.
    verify: callable(prompt, text) -> risk in [0, 1], a Verification receipt, or None.
    calibration: dict or path to the JSON written by scripts/74_car.py (one loop-level bar per budget,
    stored as a per-attempt list; per-attempt bars also work).
    order: "calibrated" (default; uniformly random model order, as calibration) or "decorrelated" (the fallback least
    correlated with what failed). Neither order certifies live traffic."""

    def __init__(self, models: dict, verify: Callable, calibration, budget: float = 0.15, order: str = "calibrated",
                 seed: int | None = None, *, requested_budget: str | None = None):
        assert order in ("calibrated", "decorrelated"), order
        cal = json.loads(Path(calibration).read_text(encoding="utf-8")) if isinstance(calibration, (str, Path)) else calibration
        b = cal["budgets"][str(budget)]
        self.models, self.verify, self.budget, self.delta = models, verify, budget, cal["delta"]
        self.requested_budget = str(budget) if requested_budget is None else requested_budget
        self.taus = [valid_score(t) for t in b["taus"]]
        if any(t is None for t in self.taus):
            raise ValueError("Invalid retrospective threshold")
        self.corr = cal.get("corr", {})
        self.cal = cal
        self.order, self.rng, self.adapted = order, np.random.default_rng(seed), False

    def adapt(self, unlabeled_scores, seed: int = 0) -> float:
        """Label-free bar for a new generator from its verifier scores alone (law-based shift estimate), applied as
        the single bar at every attempt. This remains a heuristic."""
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

    def _metadata(self, **details) -> dict:
        return {
            "covered": False,
            "certificate_available": False,
            "requested_budget": self.requested_budget,
            "effective_budget": self.budget,
            "budget": self.budget,  # legacy alias for the effective threshold selector
            "scope": "live_uncertified",
            **details,
        }

    def stream(self, prompt: str, first: str | None = None, *, require_certificate: bool = False):
        """Yield one terminal result; strict mode never calls a model or checker."""
        if require_certificate:
            yield "result", Result(None, "abstained", certificate=self._metadata(
                reason="certificate_required_but_unavailable"))
            return

        tried, log = [], []
        for k in range(min(len(self.taus), len(self.models))):
            name = self._next(tried, first)
            tau = self.taus[k]
            yield "attempt", {"k": k + 1, "model": name, "threshold": tau}
            out = self.models[name](prompt)
            if not isinstance(out, str):
                out = ""
            yield "output", {"k": k + 1, "text": out}
            verdict = self.verify(prompt, out) if out.strip() else None
            if isinstance(verdict, Verification):
                s = valid_score(verdict.score)
                sentences = verdict.sentences if s is not None else ()
            else:
                s = valid_score(verdict)
                sentences = ()
            accepted = s is not None and s < tau
            log.append(Attempt(name, out, s, tau, accepted, sentences))
            tried.append(name)
            yield "verdict", log[-1]
            if accepted:
                yield "result", Result(out, "accepted_uncertified", log, self._metadata(
                    attempt=k + 1, threshold=tau, reason="retrospective_replay_is_not_live_certification"))
                return
        yield "result", Result(None, "abstained", log, self._metadata(reason="no_attempt_met_a_valid_threshold"))

    def run(self, prompt: str, first: str | None = None, *, require_certificate: bool = False) -> Result:
        for kind, ev in self.stream(prompt, first, require_certificate=require_certificate):
            if kind == "result":
                return ev
