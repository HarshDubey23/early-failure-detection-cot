"""The proxy uses OpenAI response shapes without claiming live certification."""
import json

import pytest
from fastapi.testclient import TestClient

from choke import server

ANSWERS = {"llama-3.1-8b-instant": "It is 300 metres tall.", "openai/gpt-oss-20b": "It is 226 metres tall."}


def _client(monkeypatch, answers=ANSWERS):
    monkeypatch.setattr(server, "MODELS", ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "openai/gpt-oss-20b"])
    monkeypatch.setattr(server, "generate", lambda m, msgs, p=None: answers.get(m, "It is 300 metres tall."))
    monkeypatch.setattr(server, "verify", lambda prompt, a: 0.9 if "300" in a else 0.05)
    return TestClient(server.app)


def _ask(c, **extra):
    return c.post("/v1/chat/completions", json={"model": "llama-3.1-8b-instant", **extra,
                                                "messages": [{"role": "user", "content": "The dam is 226 m tall. How tall?"}]})


def test_failed_answer_is_retried_on_another_family_and_accepted_uncertified(monkeypatch):
    r = _ask(_client(monkeypatch))
    j = r.json()
    assert r.status_code == 200 and r.headers["x-choke-status"] == "accepted_uncertified"
    assert j["object"] == "chat.completion" and j["choices"][0]["message"]["content"] == "It is 226 metres tall."
    # the other Llama is skipped: same family as the model that just failed
    assert [a["model"] for a in j["choke"]["attempts"]] == ["llama-3.1-8b-instant", "openai/gpt-oss-20b"]
    assert j["choke"]["certificate"]["attempt"] == 2
    assert j["choke"]["certificate"]["covered"] is False
    assert "confidence" not in j["choke"]["certificate"] and "claim" not in j["choke"]["certificate"]


def test_unverifiable_answer_becomes_a_refusal_not_a_guess(monkeypatch):
    j = _ask(_client(monkeypatch, answers={})).json()
    assert j["choke"]["status"] == "abstained"
    assert j["choices"][0]["message"]["content"] == server.ABSTAIN


def test_streaming_clients_get_valid_chunks(monkeypatch):
    r = _ask(_client(monkeypatch), stream=True)
    lines = [line for line in r.text.split("\n\n") if line]
    assert lines[-1] == "data: [DONE]" and '"content": "It is 226 metres tall."' in lines[0]


def test_an_honest_not_in_the_document_is_not_a_hallucination():
    assert server.says_not_in_source("The provided document does not give information about the designer of the dam.")
    assert server.says_not_in_source("I'm sorry, but the document does not include who designed it.")
    assert not server.says_not_in_source("The dam was designed by M. Visvesvaraya in 1946.")
    # a claim riding along with the refusal phrase in the same sentence is still checked
    assert not server.says_not_in_source("The document does not mention the cost, but it was designed by M. Visvesvaraya.")


def test_a_refusal_sentence_does_not_hide_a_claim_next_to_it(monkeypatch):
    class Det:
        def score(self, prompt, answer):
            return {"sent_scores": [0.9, 0.95], "score_complete": True, "covered_chars": len(answer)}               # the detector flags both sentences
    monkeypatch.setattr(server, "detector", lambda: Det())
    risk = server.verify("doc", "The document does not mention the cost. It was designed by M. Visvesvaraya.")
    assert risk is not None and risk.score == 0.95                                        # both sentences must really be scored


def _strict_client(monkeypatch):
    def forbidden(*args):
        raise AssertionError("must abstain without provider or verifier")

    c = _client(monkeypatch)
    monkeypatch.setattr(server, "generate", forbidden)
    monkeypatch.setattr(server, "verify", forbidden)
    return c


@pytest.mark.parametrize("stream", [False, True])
def test_strict_api_never_calls_runtime_and_explains_abstention(monkeypatch, stream):
    r = _ask(_strict_client(monkeypatch), require_certificate=True, stream=stream)
    assert r.status_code == 200 and r.headers["x-choke-status"] == "abstained"
    if stream:
        chunks = _sse(r)
        assert chunks[0]["choices"][0]["delta"]["content"] == server.ABSTAIN
        j = chunks[-1]
    else:
        j = r.json()
        assert j["choices"][0]["message"]["content"] == server.ABSTAIN
    tr = j["choke"]
    assert tr["attempts"] == [] and tr["output"] is None
    assert tr["certificate"]["reason"] == "certificate_required_but_unavailable"
    assert tr["certificate"]["covered"] is False


def _sse(response):
    return [json.loads(line[6:]) for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"]


def test_console_strict_screen_never_calls_verifier(monkeypatch):
    r = _strict_client(monkeypatch).post("/choke/run", json={"require_certificate": True, "answer": "claim"})
    tr = _sse(r)[0]["trace"]
    assert tr["status"] == "abstained" and tr["attempts"] == []


def test_unsupported_budget_is_visible_and_fallback_is_explicit(monkeypatch):
    r = _ask(_client(monkeypatch), choke_budget=0.17)
    tr = r.json()["choke"]
    assert tr["requested_budget"] == "0.17" and tr["effective_budget"] == 0.2
    assert tr["certificate"]["requested_budget"] == "0.17" and tr["certificate"]["effective_budget"] == 0.2
    assert tr["certificate"]["covered"] is False


@pytest.mark.parametrize("evidence", [
    {}, {"sent_scores": []}, {"sent_scores": [0.0], "score_complete": True},
    {"sent_scores": [0.0, 0.0, 0.0], "score_complete": True},
    {"sent_scores": [0.0, None], "score_complete": True},
    {"sent_scores": [0.0, float("nan")], "score_complete": True},
    {"sent_scores": [0.0, 0.0], "score_complete": False}, {"sent_scores": [0.0, 0.0]},
    {"sent_scores": [0.0, 0.0], "score_complete": True, "covered_chars": 3},
    {"sent_scores": [0.0, 0.0], "score_complete": True, "covered_chars": None},
])
def test_real_verifier_mutation_cannot_accept_invalid_sentences(monkeypatch, evidence):
    class Det:
        def score(self, prompt, answer):
            return {"covered_chars": len(answer), **evidence}
    monkeypatch.setattr(server, "detector", Det)
    monkeypatch.setattr(server, "generate", lambda *_: "A claim. Another claim.")
    monkeypatch.setattr(server, "MODELS", ["a"])
    tr = _ask(TestClient(server.app)).json()["choke"]
    assert tr["status"] == "abstained"
    assert tr["attempts"] and tr["attempts"][0]["score"] is None
    assert not tr["attempts"][0]["accepted"]


def test_real_verifier_admits_complete_scores_only_as_heuristic(monkeypatch):
    class Det:
        def score(self, prompt, answer):
            return {"sent_scores": [0.0, 0.1], "score_complete": True, "covered_chars": len(answer)}
    monkeypatch.setattr(server, "detector", Det)
    monkeypatch.setattr(server, "generate", lambda *_: "A claim. Another claim.")
    monkeypatch.setattr(server, "MODELS", ["a"])
    tr = _ask(TestClient(server.app)).json()["choke"]
    assert tr["status"] == "accepted_uncertified" and tr["certificate"]["covered"] is False


def test_strict_header_cannot_be_weakened_by_body(monkeypatch):
    r = _strict_client(monkeypatch).post("/v1/chat/completions", json={"require_certificate": False},
                                        headers={"x-choke-require-certificate": "true"})
    assert r.json()["choke"]["certificate"]["reason"] == "certificate_required_but_unavailable"


def test_valid_budget_header_is_normalized_without_erasing_requested_value(monkeypatch):
    c = _client(monkeypatch)
    r = c.post("/v1/chat/completions", json={"model": "openai/gpt-oss-20b"},
               headers={"x-choke-budget": ".150"})
    tr = r.json()["choke"]
    assert tr["requested_budget"] == ".150" and tr["effective_budget"] == .15
