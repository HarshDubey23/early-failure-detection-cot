"""choke.Guard: per-attempt thresholds, decorrelated fallback, abstention, label-free adaptation."""
import numpy as np

from choke import Guard
from choke import risk

CAL = {"delta": 0.1, "budgets": {"0.15": {"taus": [0.5, 0.2, 0.1]}},
       "corr": {"a": {"b": 0.9, "c": 0.1}, "b": {"a": 0.9, "c": 0.2}, "c": {"a": 0.1, "b": 0.2}}}


def _guard(scores):
    models = {m: (lambda p, m=m: f"answer from {m}") for m in ("a", "b", "c")}
    return Guard(models, lambda p, out: scores[out[-1]], CAL, budget=0.15)


def test_first_pass_is_certified_with_its_attempt():
    r = _guard({"a": 0.3, "b": 0.0, "c": 0.0}).run("q")
    assert r.status == "certified" and r.output == "answer from a"
    assert r.certificate["attempt"] == 1 and r.certificate["threshold"] == 0.5


def test_fallback_skips_the_correlated_model_and_uses_the_stricter_retry_threshold():
    # a fails; b is 0.9 correlated with a, c only 0.1, so c is tried next, against tau_2 = 0.2
    r = _guard({"a": 0.9, "b": 0.0, "c": 0.15}).run("q")
    assert [x.model for x in r.attempts] == ["a", "c"]
    assert r.status == "certified" and r.attempts[-1].threshold == 0.2


def test_a_retry_score_that_would_pass_first_time_is_rejected():
    # 0.3 passes tau_1 = 0.5 but not the retry thresholds: retry inflation in action
    r = _guard({"a": 0.9, "b": 0.3, "c": 0.3}).run("q")
    assert r.status == "abstained" and r.output is None and len(r.attempts) == 3


def test_adapt_tracks_a_new_generator_without_labels():
    rng = np.random.default_rng(0)
    h = (rng.random(4000) < 0.3).astype(int)
    s = np.clip(rng.normal(0.25 + 0.5 * h, 0.15), 0, 1)
    cal = dict(CAL, calibration_scores=np.c_[s, h].tolist())
    g = Guard({"a": str}, lambda p, o: 0.0, cal, budget=0.15)
    h_bad = (rng.random(4000) < 0.7).astype(int)              # a much worse generator, labels never shown
    t_good = g.adapt(np.clip(rng.normal(0.25 + 0.5 * h, 0.15), 0, 1))
    t_bad = g.adapt(np.clip(rng.normal(0.25 + 0.5 * h_bad, 0.15), 0, 1))
    assert 0 < t_bad < t_good                                 # worse generator -> stricter first threshold
    assert t_good in risk.TAUS
