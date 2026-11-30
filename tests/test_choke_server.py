"""The proxy's contract: an OpenAI-shaped response, a certificate or a refusal, retries on a different family."""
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


def test_failed_answer_is_retried_on_another_family_and_certified(monkeypatch):
    r = _ask(_client(monkeypatch))
    j = r.json()
    assert r.status_code == 200 and r.headers["x-choke-status"] == "certified"
    assert j["object"] == "chat.completion" and j["choices"][0]["message"]["content"] == "It is 226 metres tall."
    # the other Llama is skipped: same family as the model that just failed
    assert [a["model"] for a in j["choke"]["attempts"]] == ["llama-3.1-8b-instant", "openai/gpt-oss-20b"]
    assert j["choke"]["certificate"]["attempt"] == 2
    assert j["choke"]["certificate"]["covered"] is False      # caller-chosen model + decorrelated order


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
            return {"sent_scores": [0.9, 0.95]}               # the detector flags both sentences
    monkeypatch.setattr(server, "detector", lambda: Det())
    risk = server.verify("doc", "The document does not mention the cost. It was designed by M. Visvesvaraya.")
    assert risk == 0.95                                        # the refusal sentence is cleared, the claim is not
