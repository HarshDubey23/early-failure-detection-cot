"""choke.Guard: per-attempt thresholds, retry order, abstention, label-free adaptation, the exact retrospective bound."""
import numpy as np

from choke import Guard
from choke import risk

CAL = {"delta": 0.1, "budgets": {"0.15": {"taus": [0.5, 0.2, 0.1]}},
       "corr": {"a": {"b": 0.9, "c": 0.1}, "b": {"a": 0.9, "c": 0.2}, "c": {"a": 0.1, "b": 0.2}}}


def _guard(scores, order="decorrelated", seed=None):
    models = {m: (lambda p, m=m: f"answer from {m}") for m in ("a", "b", "c")}
    return Guard(models, lambda p, out: scores[out[-1]], CAL, budget=0.15, order=order, seed=seed)


def test_first_pass_is_accepted_uncertified_with_its_attempt():
    r = _guard({"a": 0.3, "b": 0.0, "c": 0.0}).run("q")
    assert r.status == "accepted_uncertified" and r.output == "answer from a"
    assert r.certificate["attempt"] == 1 and r.certificate["threshold"] == 0.5


def test_fallback_skips_the_correlated_model_and_uses_the_stricter_retry_threshold():
    # a fails; b is 0.9 correlated with a, c only 0.1, so c is tried next, against tau_2 = 0.2
    r = _guard({"a": 0.9, "b": 0.0, "c": 0.15}).run("q")
    assert [x.model for x in r.attempts] == ["a", "c"]
    assert r.status == "accepted_uncertified" and r.attempts[-1].threshold == 0.2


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
    assert len(set(g.taus)) == 1 and g.taus[0] == t_bad       # one bar for the whole loop, not just attempt 1


def test_calibrated_order_is_random_but_never_certifies_live_traffic():
    firsts = {_guard({"a": 0.0, "b": 0.0, "c": 0.0}, "calibrated", s).run("q").attempts[0].model for s in range(30)}
    assert firsts == {"a", "b", "c"}                          # uniform over models, as stage 74 calibrates
    r = _guard({"a": 0.0, "b": 0.0, "c": 0.0}, "calibrated", 0).run("q")
    assert r.status == "accepted_uncertified"
    assert r.certificate["covered"] is False
    assert "confidence" not in r.certificate and "claim" not in r.certificate
    assert not _guard({"a": 0.0, "b": 0.0, "c": 0.0}, "calibrated", 0).run("q", first="b").certificate["covered"]
    assert not _guard({"a": 0.0, "b": 0.0, "c": 0.0}).run("q").certificate["covered"]


def test_bound_uses_one_random_chain_per_source():
    q = np.repeat(np.arange(50), 4)                           # 50 sources, 4 correlated chains each
    w = np.stack([np.full(200, 0.25), q])
    pick = risk.one_per_source(w)
    assert pick.sum() == 50 and len(np.unique(q[pick])) == 50
    h = np.repeat(np.arange(50) < 5, 4)                       # 5 sources wrong on every chain
    assert risk.bound(w, h, np.ones(200, bool), 0.1) == risk.cp_upper(5, 50, 0.1)


def test_certificate_required_abstains_without_generation_or_scoring():
    def forbidden(*args):
        raise AssertionError("strict mode must abstain before calling either callable")

    g = Guard({"a": forbidden}, forbidden, CAL)
    assert [(k, v.status) for k, v in g.stream("q", require_certificate=True)] == [("result", "abstained")]
    r = g.run("q", require_certificate=True)
    assert r.output is None and not r.attempts
    assert r.certificate["reason"] == "certificate_required_but_unavailable"


def test_empty_or_nonscalar_nonfinite_scores_do_not_pass():
    for answer, score in [("", 0.1), ("   ", 0.1), ("a", None), ("a", np.nan), ("a", np.inf),
                          ("a", -1), ("a", [0.1]), ("a", False), ("a", "0.1")]:
        r = Guard({"a": lambda p: answer}, lambda p, o: score, CAL).run("q")
        assert r.status == "abstained" and r.output is None
        assert r.attempts[0].score is None and not r.attempts[0].accepted
