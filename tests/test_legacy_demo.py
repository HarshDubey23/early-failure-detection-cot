import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import TestCase, mock

# Build the module with inert Gradio widgets so the test needs no UI or model download.
class _Widget:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def click(self, *_):
        pass

    def submit(self, *_):
        pass


_g = ModuleType("gradio")
_g.Error = ValueError
for _name in ("Blocks", "HTML", "Row", "Column", "Textbox", "File", "Radio", "Tab", "Slider", "Button", "Examples"):
    setattr(_g, _name, _Widget)
_spec = importlib.util.spec_from_file_location("legacy_demo", Path(__file__).resolve().parents[1] / "app" / "app.py")
demo = importlib.util.module_from_spec(_spec)
with mock.patch.dict("sys.modules", gradio=_g):
    _spec.loader.exec_module(demo)


class LegacyDemoTest(TestCase):
    answer = "First clear sentence. Second additional sentence."

    def score_result(self, scores, coverage=None):
        return {
            "sent_scores": scores,
            "covered_chars": len(self.answer) if coverage is None else coverage,
        }

    def fake_detector(self, result):
        return mock.patch.object(demo, "detector", return_value=SimpleNamespace(score=mock.Mock(return_value=result)))

    def ask(self, drafts):
        with mock.patch.object(demo, "generate", side_effect=drafts), mock.patch.object(demo, "API_KEY", "fake"):
            return list(demo.ask("Sample document context.", None, "A question?", "Balanced", len(drafts)))[-1]

    def test_empty_invalid_incomplete_scores_raise(self):
        for result in (
            None, {"sent_scores": [0.0, 0.0]}, self.score_result([]), self.score_result([0.0]),
            self.score_result([0.0, 0.0, 0.0]), self.score_result([0.0, 0.0], 2),
            self.score_result([0.0, float("nan")]), self.score_result([0.0, float("inf")]),
            self.score_result([0.0, 1.01]), self.score_result([0.0, True]), self.score_result([0.0, "0"]),
        ):
            with self.subTest(result=result), self.fake_detector(result):
                with self.assertRaises(demo.DetectorCheckError):
                    demo.check("context", self.answer)

    def test_accept_valid_with_trailing_whitespace(self):
        with self.fake_detector(self.score_result([0.1, 0.5])):
            scores = demo.check("context", self.answer + " \n")
            self.assertEqual([v for _, v in scores], [0.1, 0.5])

    def test_blank_or_invalid_never_display_a_pass(self):
        for draft in ("", self.answer):
            with self.subTest(draft=draft), self.fake_detector(self.score_result([])):
                trace, card = self.ask([draft])
                self.assertIn("no detector decision", trace.lower())
                self.assertIn('class="card none"', card)
                self.assertNotIn("No sentences flagged", card)

    def test_ask_valid_and_trimmed_are_distinct(self):
        with self.fake_detector(self.score_result([0.05, 0.02])):
            _, card = self.ask([self.answer])
            self.assertIn("No sentences flagged", card)
            self.assertIn("not fact verification", card)
            self.assertNotIn("Verified", card)
        with self.fake_detector(self.score_result([0.05, 0.99])):
            _, card = self.ask([self.answer])
            self.assertIn("Trimmed excerpt (uncalibrated policy)", card)
            self.assertIn("Removing sentences can change meaning", card)

    def test_check_only_invalid_or_flagged(self):
        for result, label in ((self.score_result([]), "No detector decision"),
                              (self.score_result([0.05, 0.95]), "1 flagged sentence")):
            with self.subTest(result=result), self.fake_detector(result):
                _, card = list(demo.check_only("context", None, "", self.answer, "Balanced"))[-1]
                self.assertIn(label, card)
                self.assertNotIn("Fully supported", card)

    def test_detector_exception_fails_closed(self):
        failing = SimpleNamespace(score=mock.Mock(side_effect=RuntimeError("backend payload must not leak")))
        with mock.patch.object(demo, "detector", return_value=failing):
            trace, card = self.ask([self.answer])
        self.assertIn("No detector decision", card)
        self.assertNotIn("backend payload", card + trace)

