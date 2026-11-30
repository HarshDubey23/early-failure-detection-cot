"""Stage 71 invariants: the law-based curve, the bound and the threshold search."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("rc", Path(__file__).resolve().parents[1] / "scripts" / "71_risk_control.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)


def _data(n=4000, h=0.4, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < h).astype(int)
    s = np.clip(rng.normal(0.3 + 0.4 * y, 0.2), 0, 1)
    return s, y


def test_law_equals_direct_rate_without_shift():
    # Proposition 3 is Bayes' rule: on the same data, the law-based curve is exactly P(h | pass)
    s, y = _data()
    curve, h_t = rc.law_curve(s, y, s)
    n, k = rc.pass_stats(s, y)
    ok = n > 0
    assert abs(h_t - y.mean()) < 1e-9
    assert np.allclose(curve[ok], (k / np.maximum(n, 1))[ok])


def test_law_tracks_label_shift():
    # same detector behaviour, different generator hallucination rate: the law recovers the target's h
    s_src, y_src = _data(h=0.5, seed=1)
    s_tgt, y_tgt = _data(h=0.15, seed=2)
    _, h_t = rc.law_curve(s_src, y_src, s_tgt)
    assert abs(h_t - 0.15) < 0.03


def test_cp_upper_bounds():
    assert rc.cp_upper(0, 50) < 0.06 and rc.cp_upper(10, 10) == 1.0
    assert rc.cp_upper(5, 100) > 0.05            # the bound sits above the point estimate


def test_fixed_sequence_stops_at_first_failure():
    b = np.full(len(rc.TAUS), 0.5)
    b[:5] = 0.05
    b[7] = 0.01                                  # a later pass after a failure must not be used
    assert rc.fixed_sequence(b, 0.1) == rc.TAUS[4]
    assert rc.fixed_sequence(np.full(len(rc.TAUS), 0.9), 0.1) == 0.0


car_spec = importlib.util.spec_from_file_location("car", Path(__file__).resolve().parents[1] / "scripts" / "74_car.py")
car = importlib.util.module_from_spec(car_spec)
car_spec.loader.exec_module(car)


def test_car_keeps_each_attempt_within_budget_when_retries_are_riskier():
    # questions differ in difficulty, so a question that reached a retry is harder: one shared tau lets the
    # retry's pass rate exceed eps, per-attempt thresholds must not
    rng = np.random.default_rng(1)
    n = 6000
    d = rng.random(n)                                           # per-question difficulty shared by all attempts
    H = (rng.random((n, car.K)) < d[:, None]).astype(int)
    S = np.clip(rng.normal(0.25 + 0.45 * H, 0.2), 0, 1)
    w = np.stack([np.ones(n), np.arange(n)])                    # one chain per question
    eps = 0.15
    taus = car.calibrate_car(S, H, w, eps)
    reach = np.ones(n, bool)
    for k, t in enumerate(taus):
        acc = reach & (S[:, k] < t)
        if acc.sum() >= 50:
            assert H[acc, k].mean() <= eps
        reach &= S[:, k] >= t
    assert taus[0] > 0                                          # it still answers
    assert car.evaluate(S, H, w, taus)["pi"] <= eps


def test_loop_threshold_is_one_bar_and_holds_the_delivered_rate():
    # the shipped calibration (round 4): one bar for every attempt, chosen on what the chain delivers
    from choke import risk
    rng = np.random.default_rng(2)
    n = 6000
    d = rng.random(n)
    H = (rng.random((n, car.K)) < d[:, None]).astype(int)
    S = np.clip(rng.normal(0.25 + 0.45 * H, 0.2), 0, 1)
    w = np.stack([np.ones(n), np.arange(n)])
    taus = risk.loop_threshold(S, H, w, 0.15)
    assert len(set(taus)) == 1 and taus[0] > 0
    assert car.evaluate(S, H, w, taus)["pi"] <= 0.15
    assert taus == car.calibrate_chain(S, H, w, 0.15)
