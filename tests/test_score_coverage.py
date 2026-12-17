"""Detector token completeness without any model downloads or hardware."""
import math

from src.recovery.engine import LettuceDetector, token_probs_to_sentences


def test_fully_scored_answer_keeps_legacy_scores_and_spans():
    out = token_probs_to_sentences("Alpha. Beta.  ", [(0, 6, 0.2), (6, 12, 0.8)])
    assert out == {
        "sent_scores": [0.2, 0.8],
        "spans": [{"start": 6, "end": 12, "confidence": 0.8}],
        "n_sent": 2,
        "covered_chars": 12,
        "score_complete": True,
    }


def test_whole_unscored_sentence_cannot_count_as_complete():
    out = token_probs_to_sentences("Alpha. Beta.", [(0, 6, 0.2)])
    assert out["sent_scores"] == [0.2, 0.0]  # frozen archive behavior only
    assert not out["score_complete"]


def test_full_rightmost_offset_does_not_hide_an_interior_gap():
    out = token_probs_to_sentences("Alpha. Beta.", [(2, 6, 0.2), (7, 12, 0.1)])
    assert out["covered_chars"] == len("Alpha. Beta.")
    assert not out["score_complete"]


def test_token_assigned_to_first_sentence_does_not_cover_second():
    out = token_probs_to_sentences("Alpha. Beta.", [(0, 8, 0.2), (8, 12, 0.1)])
    assert out["sent_scores"] == [0.2, 0.1]
    assert not out["score_complete"]


def test_invalid_score_or_offset_is_not_complete():
    for token in [(0, 6, math.nan), (0, 6, math.inf), (0, 6, -0.1), (0, 6, 1.1), (-1, 6, 0.0), (0, 7, 0.0)]:
        assert not token_probs_to_sentences("Alpha.", [token])["score_complete"]


def test_blank_batch_path_returns_incomplete_without_touching_model():
    detector = LettuceDetector.__new__(LettuceDetector)
    detector.torch = detector.bs = 1
    assert detector.score("", "  ") == {"sent_scores": [], "spans": [], "n_sent": 0, "score_complete": False}
    assert not token_probs_to_sentences("  ", [])["score_complete"]
