"""Stage 63 replay: costs are charged honestly and the trigger fires where it should."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("rp", Path(__file__).resolve().parents[1] / "scripts" / "63_restart_replay.py")
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)


def S(tokens, correct, markers=()):
    return {"tokens": tokens, "correct": correct, "markers": np.array(markers, float)}


def test_aborted_tokens_are_charged_and_last_sample_always_finishes():
    p = [S(6144, False), S(2000, True)]
    assert rp.run(p, lambda s: 1000) == (True, 1000 + 2000)    # first aborted at 1000; last runs to its end
    assert rp.run(p, lambda s: None) == (False, 6144)            # never abort: first sample decides


def test_a_sample_that_finishes_before_the_cap_is_kept():
    assert rp.run([S(800, True), S(500, False)], lambda s: 1024) == (True, 800)


def test_trigger_needs_theta_markers_inside_the_window():
    s = S(5000, False, [300, 900, 1500, 2000, 2100, 2200])     # spread out, then a burst of three
    assert rp.trigger(s, 3) == 2200
    assert rp.trigger(s, 4) is None


def test_marker_positions_scale_from_characters_to_tokens():
    s = rp.sample({"text": "x" * 100 + "\nWait, no.", "gen_tokens": 200, "correct": False})
    assert len(s["markers"]) == 1 and abs(s["markers"][0] - 101 * 200 / 110) < 1e-9   # "Wait" starts at char 101


def test_placebo_keeps_each_attempts_abort_rate_and_timing_but_moves_them():
    pos = np.array([[100.0, np.nan], [np.nan, 300.0], [500.0, 700.0], [np.nan, np.nan]])
    pl = rp.placebo(pos, np.random.default_rng(0))
    for j in range(2):
        a, b = pos[:, j], pl[:, j]
        assert np.isnan(a).sum() == np.isnan(b).sum() and sorted(a[~np.isnan(a)]) == sorted(b[~np.isnan(b)])


def test_run_positions_aborts_only_where_a_position_is_given():
    p = [S(6144, False), S(2000, True), S(1000, False)]
    assert rp.run_positions(p, [np.nan, 500.0, 0.0]) == (False, 6144)          # first never aborts
    assert rp.run_positions(p, [1000.0, np.nan, 0.0]) == (True, 1000 + 2000)


def test_length_rule_restarts_once_and_charges_the_abort():
    assert rp.length_first([S(6144, False), S(2000, True), S(10, False)], 5000) == (True, 5000 + 2000)
    assert rp.length_first([S(3000, True), S(2000, False)], 5000) == (True, 3000)
