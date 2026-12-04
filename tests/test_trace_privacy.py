"""Current request receipts are isolated; shared history contains no content."""
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from fastapi.testclient import TestClient

from choke import server

ANSWER = "An answer common to both requests."


def _ask(question, budget=None):
    return TestClient(server.app).post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": question}],
        "choke_budget": budget,
    }).json()["choke"]


def test_duplicate_answers_keep_each_attempts_evidence(monkeypatch):
    values = iter([0.99, 0.05])

    class Detector:
        def score(self, _prompt, answer):
            return {"sent_scores": [next(values)], "score_complete": True, "covered_chars": len(answer)}

    monkeypatch.setattr(server, "detector", Detector)
    monkeypatch.setattr(server, "MODELS", ["a", "b"])
    monkeypatch.setattr(server, "generate", lambda *_: ANSWER)
    trace = _ask("a test question")
    assert trace["status"] == "accepted_uncertified"
    assert [a["sentences"] for a in trace["attempts"]] == [[[ANSWER, 0.99]], [[ANSWER, 0.05]]]


def test_concurrent_current_receipts_have_no_shared_answer_cache(monkeypatch):
    both_scored = Barrier(2)

    class Detector:
        def score(self, prompt, answer):
            score = 0.05 if prompt == "first context" else 0.88
            both_scored.wait(timeout=5)
            return {"sent_scores": [score], "score_complete": True, "covered_chars": len(answer)}

    monkeypatch.setattr(server, "detector", Detector)
    monkeypatch.setattr(server, "MODELS", ["a"])
    monkeypatch.setattr(server, "generate", lambda *_: ANSWER)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_ask, "first context")
        second = pool.submit(_ask, "second context")
        f, s = first.result(timeout=10), second.result(timeout=10)
    assert f["attempts"][0]["sentences"] == [[ANSWER, 0.05]]
    assert s["attempts"][0]["sentences"] == [[ANSWER, 0.88]]


def test_history_excludes_content_and_raw_budget_but_current_trace_unchanged(monkeypatch):
    sentinels = ("only my private question", ANSWER, "only my private budget string")
    monkeypatch.setattr(server, "TRACES", deque(maxlen=200))
    monkeypatch.setattr(server, "MODELS", ["a"])
    monkeypatch.setattr(server, "verify", lambda *_: server.Verification(0.01, ((ANSWER, 0.01),)))
    monkeypatch.setattr(server, "generate", lambda *_: ANSWER)
    trace = _ask(sentinels[0], budget=sentinels[2])
    assert all(v in json.dumps(trace) for v in sentinels)

    history = TestClient(server.app).get("/choke/traces")
    assert history.status_code == 200
    assert all(v not in history.text for v in sentinels)
    row, = history.json()
    assert set(row) == {"id", "time", "source", "status", "effective_budget", "ms", "attempt_count"}
    assert row["id"] == trace["id"]
    assert row["status"] == "accepted_uncertified" and row["attempt_count"] == 1


def test_console_check_keeps_current_sentence_receipt(monkeypatch):
    monkeypatch.setattr(server, "verify", lambda *_: server.Verification(0.01, ((ANSWER, 0.01),)))
    resp = TestClient(server.app).post("/choke/run", json={"question": "question", "answer": ANSWER})
    event = json.loads(resp.text.splitlines()[0].removeprefix("data: "))
    assert event["type"] == "checked"
    assert event["sentences"] == [[ANSWER, 0.01]]
    assert event["covered"] is False
