"""Deterministic tests of the live demo: theory, archive replay, engine semantics, store, providers and API.

TEST DOUBLES: FakeVerifier, FakeRegistry, fake_generate and the httpx MockTransport below exist only in this file,
so the engine and API can be tested without network or model weights. The application never uses them.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from choke import benchmark as B
from choke import compare as C
from choke import theory as T
from choke.providers import Generation, GenerationError, Provider, generate
from choke.store import Store

ROOT = Path(__file__).resolve().parents[1]
DOC = "The Eiffel Tower was completed in 1889 and is 330 metres tall."
Q = "When was the Eiffel Tower completed?"


# ---------------- theory ----------------

def _research():
    spec = importlib.util.spec_from_file_location("alb", ROOT / "research/retry-label-budget/audit_label_budget.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("tau", [0.3, 0.5, 0.7])
@pytest.mark.parametrize("k", [2, 3])
def test_capped_law_matches_research_script(tau, k):
    m = _research()
    z = T.capped_law(T.pools(pd.read_csv(ROOT / "results/riskcontrol/scores.csv"), tau), k)
    zr = m.moments(m.groups(ROOT / "results/riskcontrol/scores.csv", tau), k)
    for a, b in (("c1", "c1"), ("ck", "ck"), ("r1", "r1"), ("rk", "rk"), ("late", "late")):
        assert z[a] == pytest.approx(zr[b], abs=1e-12)


def test_projection_bounds_reproduce_the_sharp_matched_moment_worlds():
    """research/retry-label-budget reports two pool laws with the same first-answer law and coverage whose capped
    risks are 9.34% and 23.55% (LettuceDetect, cutoff 0.5, K=3): the LP endpoints must be exactly those."""
    z = T.capped_law(T.pools(pd.read_csv(ROOT / "results/riskcontrol/scores.csv"), 0.5), 3)
    lo, hi = T.projection_bounds(z, 3)
    assert (round(lo, 4), round(hi, 4)) == (0.0934, 0.2355)
    nlo, nhi = T.nesting_bounds(z["c1"], z["r1"], z["ck"])
    assert nlo <= lo <= z["rk"] <= hi <= nhi


def test_transfer_identity_and_g():
    assert T.g(6, 0, 3) == 0 and T.g(6, 6, 1) == 1 and T.g(4, 1, 2) == pytest.approx(0.5)
    z = T.capped_law([(0.5, 4, 2, 1, 2), (0.5, 4, 1, 0, 1)], 2)
    assert z["rk"] == pytest.approx(z["mix"] * z["r1"] + (1 - z["mix"]) * z["late"])


def test_audit_decisions_are_exact_binomial():
    assert T.audit(30, 256, 0.2)["decision"] == "safe"
    assert T.audit(80, 256, 0.2)["decision"] == "unsafe"
    assert T.audit(50, 256, 0.2)["decision"] == "undecided"
    lo, hi = T.audit(0, 10, 0.2)["cp_interval"]
    assert lo == 0 and 0 < hi < 1
    for bad in ((5, 3, 0.2), (1, 10, 1.5), (-1, 10, 0.2)):
        with pytest.raises(ValueError):
            T.audit(*bad)


def test_paired_identification_flags_nesting_violations():
    ok = [{"first_delivered": True, "first_wrong": False, "capped_delivered": True, "capped_wrong": False},
          {"first_delivered": False, "first_wrong": False, "capped_delivered": True, "capped_wrong": True}]
    r = T.paired_identification(ok)
    assert r["identified"] and r["RK"] == 0.5 and r["late_risk"] == 1.0
    bad = ok + [{"first_delivered": True, "first_wrong": False, "capped_delivered": False, "capped_wrong": False}]
    assert T.paired_identification(bad)["nesting_violations"] == 1


def test_assumption_checks():
    df = pd.read_csv(ROOT / "results/riskcontrol/scores.csv")
    checks = {c["check"]: c["ok"] for c in T.validate_assumptions(df, 3)}
    assert checks["fixed pool: one score and one label per candidate"]
    assert checks["pool size >= cap K=3"]
    assert not {c["check"]: c["ok"] for c in T.validate_assumptions(df, 7)}["pool size >= cap K=7"]   # pools hold <= 6
    pool = df.groupby("source_id")["response_id"].apply(list).to_dict()
    rng = np.random.default_rng(0)
    orders = {s: list(rng.permutation(p)) for s, p in pool.items()}
    assert all(c["ok"] for c in T.validate_assumptions(df, 1, orders))
    orders[next(iter(orders))] = [-1]
    assert not all(c["ok"] for c in T.validate_assumptions(df, 1, orders))


# ---------------- archive replay ----------------

def test_archive_replay_reproduces_app_calibration():
    cal = json.loads((ROOT / "app/car.json").read_text())["budgets"]["0.2"]
    r = B.archive_replay("lettucedetect", cal["taus"][0], 3, n_boot=50)
    assert r["metrics"]["choke_delivered_halluc"] == pytest.approx(cal["pi"], abs=1e-9)
    assert r["metrics"]["choke_coverage"] == pytest.approx(cal["coverage"], abs=1e-9)
    assert r["metrics"]["generator_calls"] == pytest.approx(cal["calls"], abs=1e-9)
    assert r["metrics"]["choke_delivered_halluc"] == pytest.approx(r["theory"]["RK"], abs=1e-12)
    assert r["not_measured"]["tokens"] and r["not_measured"]["latency"]


def test_cap_one_is_block_policy():
    r = B.archive_replay("lettucedetect", 0.5, 1, n_boot=10)
    assert r["metrics"]["recovery"] == 0 and r["metrics"]["corruption"] == 0
    assert r["metrics"]["generator_calls"] == pytest.approx(1)


# ---------------- engine semantics ----------------

def gen(text, finish="stop"):
    return Generation(text, "m", finish, 10, 5, 3)


def test_classify_never_passes_non_substantive_answers():
    ok = {"complete": True, "score": 0.1}
    assert C.classify(None, ok, 0.5) == "inference_error"
    assert C.classify(gen("   "), ok, 0.5) == "empty"
    assert C.classify(gen("It was 1889", "length"), ok, 0.5) == "truncated"
    assert C.classify(gen("Unable to answer based on given passages."), ok, 0.5) == "refusal"
    assert C.classify(gen("1889."), None, 0.5) == "verifier_error"
    assert C.classify(gen("1889."), {"error": "x"}, 0.5) == "verifier_error"
    assert C.classify(gen("1889."), {"complete": False, "score": 0.0}, 0.5) == "verifier_incomplete"
    assert C.classify(gen("1889."), {"complete": True, "score": 0.5}, 0.5) == "rejected_unsupported"
    assert C.classify(gen("1889."), ok, 0.5) == "accepted"
    assert C.baseline_status(gen("Unable to answer based on given passages.")) == "delivered_refusal"
    assert C.baseline_status(gen("x", "length")) == "delivered_truncated"


@pytest.mark.parametrize("bad", [{"cap": 0}, {"cap": 99}, {"temperature": 5}, {"budget": "0.5"}, {"threshold": 2},
                                 {"max_tokens": 1}, {"prompt_style": "x"}, {"gen_timeout": 0}])
def test_invalid_config_rejected(bad):
    with pytest.raises(ValueError):
        C.RunConfig(**bad).validate()


def test_custom_threshold_has_no_calibration_claim():
    p = C.threshold_provenance(C.RunConfig(threshold=0.4))
    assert p["calibrated"] is False and p["threshold"] == 0.4
    assert C.threshold_provenance(C.RunConfig())["transfers_to_this_run"] is False


class FakeVerifier:
    """TEST DOUBLE: risk 0.99 for answers containing 'WRONG', else 0.01."""
    def check(self, prompt, document, answer):
        s = 0.99 if "WRONG" in answer else 0.01
        return {"verifier": "fake", "model_id": "test-double", "complete": True, "incomplete_reason": None,
                "score": s, "sentences": [{"start": 0, "end": len(answer), "text": answer, "risk": s}],
                "latency_ms": 1}


class FakeRegistry:
    """TEST DOUBLE for choke.verifiers.Registry."""
    def get(self, name):
        return FakeVerifier()

    def state(self):
        return {"lettucedetect": {"model_id": "test-double", "state": "ready"},
                "minicheck": {"model_id": "test-double", "state": "ready"}}


def scripted(replies):
    """TEST DOUBLE generator: returns the scripted replies in order (str, ('text', finish) or Exception)."""
    calls = []

    async def fake_generate(client, p, model, messages, **kw):
        calls.append({"messages": messages, **kw})
        r = replies[min(len(calls) - 1, len(replies) - 1)]
        if isinstance(r, Exception):
            raise r
        text, fin = (r, "stop") if isinstance(r, str) else r
        return Generation(text, model, fin, 100, 20, 5)
    return fake_generate, calls


def run_engine(monkeypatch, replies, **cfg):
    fake, calls = scripted(replies)
    monkeypatch.setattr(C, "generate", fake)
    prov = Provider("test", "http://test.invalid/v1", None, "m")

    async def go():
        return [e async for e in C.run_comparison(C.RunConfig(provider="test", model="m", **cfg), prov,
                                                  FakeRegistry(), DOC, Q)]
    return asyncio.run(go()), calls


def test_shared_first_candidate_then_restart_and_release(monkeypatch):
    evs, calls = run_engine(monkeypatch, ["It was WRONG in 1925.", "It was completed in 1889."], cap=3, seed=5, strategy="restart")
    types = [e["type"] for e in evs]
    base = next(e for e in evs if e["type"] == "baseline_released")
    assert base["text"] == "It was WRONG in 1925." and base["status"] == "delivered_unchecked"
    assert types.index("baseline_released") < types.index("verification_started")
    rel = evs[-1]
    assert rel["type"] == "choke_released" and rel["attempt"] == 2 and rel["text"] == "It was completed in 1889."
    assert len(calls) == 2 and calls[0]["messages"] == calls[1]["messages"]       # restart: identical prompt
    assert [c["seed"] for c in calls] == [5, 6]
    assert [e["seq"] for e in evs] == sorted(e["seq"] for e in evs)
    assert rel["prompt_tokens"] == 200 and rel["completion_tokens"] == 40


def test_abstains_at_cap_and_refusal_empty_truncated_never_release(monkeypatch):
    evs, calls = run_engine(monkeypatch, ["Unable to answer based on given passages.", "", ("It was", "length")], cap=3)
    assert evs[-1]["type"] == "abstained" and evs[-1]["reasons"] == ["refusal", "empty", "truncated"]
    assert len(calls) == 3
    assert not any(e["type"] == "choke_released" for e in evs)


def test_provider_failure_is_inference_error_not_success(monkeypatch):
    evs, _ = run_engine(monkeypatch, [GenerationError("upstream 500")], cap=2)
    assert next(e for e in evs if e["type"] == "baseline_released")["status"] == "inference_error"
    assert evs[-1]["type"] == "choke_failed" and evs[-1]["status"] == "inference_error"


def test_cancellation(monkeypatch):
    async def slow(client, p, model, messages, **kw):
        await asyncio.sleep(10)
    monkeypatch.setattr(C, "generate", slow)

    async def go():
        cancel = asyncio.Event()
        out = []
        async for e in C.run_comparison(C.RunConfig(provider="t", model="m"), Provider("t", "x", None, "m"),
                                        FakeRegistry(), DOC, Q, cancel):
            out.append(e)
            if e["type"] == "generation_started":
                asyncio.get_running_loop().call_later(0.05, cancel.set)
        return out
    evs = asyncio.run(asyncio.wait_for(go(), 5))
    assert evs[-1]["type"] == "cancelled"


# ---------------- providers ----------------

def _prov_call(handler, **kw):
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await generate(c, Provider("ollama", "http://x/v1", None, "m"), "m", [], temperature=0.7, top_p=1,
                                  max_tokens=50, seed=None, timeout=5, **kw)
    return asyncio.run(go())


def test_provider_parses_usage_and_drops_reasoning():
    def h(req):   # TEST DOUBLE upstream
        return httpx.Response(200, json={"model": "m-served", "usage": {"prompt_tokens": 7, "completion_tokens": 3},
                                         "choices": [{"finish_reason": "stop", "message": {
                                             "content": "<think>secret</think>Answer.", "reasoning": "hidden"}}]})
    g = _prov_call(h)
    assert g.text == "Answer." and g.model == "m-served" and (g.prompt_tokens, g.completion_tokens) == (7, 3)


@pytest.mark.parametrize("resp", [httpx.Response(500, text="boom"), httpx.Response(200, text="not json"),
                                  httpx.Response(200, json={"choices": []})])
def test_provider_failures_raise(resp):
    with pytest.raises(GenerationError):
        _prov_call(lambda req: resp)


def test_provider_without_key_refuses(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    async def go():
        async with httpx.AsyncClient() as c:
            await generate(c, Provider("groq", "http://x", "GROQ_API_KEY", "m"), "m", [], temperature=0.7, top_p=1,
                           max_tokens=50, seed=None, timeout=5)
    with pytest.raises(GenerationError, match="no API key"):
        asyncio.run(go())
    assert "key" not in json.dumps(Provider("groq", "http://x", "GROQ_API_KEY", "m").public()).replace("key_", "")


# ---------------- store ----------------

def test_store_records_runs_events_labels_and_csv(tmp_path):
    s = Store(str(tmp_path / "db.sqlite"))
    rid = s.create_run({"provider": "p", "model": "m"}, Q, DOC, "1889")
    s.add_event(rid, {"seq": 1, "type": "run_started", "lane": "shared", "ts": "t", "threshold": {"threshold": 0.5}})
    s.add_event(rid, {"seq": 2, "type": "abstained", "lane": "choke", "ts": "t", "status": "abstained",
                      "attempts_used": 3, "prompt_tokens": 1, "completion_tokens": 2, "wall_ms": 9, "reasons": []})
    assert s.run(rid)["choke_status"] == "abstained" and len(s.run(rid)["events"]) == 2
    assert s.label(rid, "correct", "non_answer")
    with pytest.raises(ValueError):
        s.label(rid, "great", None)
    assert "abstained" in s.runs_csv() and s.runs()[0]["label_choke"] == "non_answer"


# ---------------- API ----------------

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CHOKE_SKIP_WARMUP", "1")
    from choke import demo_api, server
    monkeypatch.setattr(demo_api.S, "store", Store(str(tmp_path / "api.sqlite")))
    monkeypatch.setattr(demo_api.S, "verifiers", FakeRegistry())
    monkeypatch.setitem(demo_api.S.providers, "test", Provider("test", "http://test.invalid/v1", None, "m"))
    with TestClient(server.app) as c:
        yield c


def sse(resp):
    return [json.loads(line[6:]) for line in resp.iter_lines() if line.startswith("data: ")]


def test_api_streams_persists_labels_and_exports(client, monkeypatch):
    fake, _ = scripted(["WRONG answer.", "It was completed in 1889."])
    monkeypatch.setattr(C, "generate", fake)
    with client.stream("POST", "/api/compare", json={"document": DOC, "question": Q, "reference": "1889",
                                                     "config": {"provider": "test", "cap": 2}}) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        evs = sse(r)
    rid = evs[0]["run_id"]
    assert evs[-1]["type"] == "choke_released"
    run = client.get(f"/api/runs/{rid}").json()
    assert run["baseline_text"] == "WRONG answer." and run["choke_status"] == "released_gate_passed"
    assert run["first_score"] == 0.99 and len(run["events"]) == len(evs) - 1
    assert client.post(f"/api/runs/{rid}/label", json={"baseline": "incorrect", "choke": "correct"}).status_code == 200
    assert client.post(f"/api/runs/{rid}/label", json={"baseline": "meh"}).status_code == 422
    assert client.get("/api/runs.csv").text.count("\n") == 2
    assert client.get(f"/api/runs/{rid}/trace.json").headers["content-disposition"].startswith("attachment")
    summ = client.get("/api/benchmark/live/summary").json()
    assert summ["human_labelled"] == 1 and summ["recovery"] == 1.0
    assert client.get("/api/theory/paired").json()["late_risk"] == 0.0


@pytest.mark.parametrize("body", [{}, {"document": DOC}, {"document": "", "question": Q},
                                  {"document": DOC, "question": Q, "config": {"cap": 0}},
                                  {"document": DOC, "question": Q, "config": {"provider": "nope"}},
                                  {"document": DOC, "question": Q, "config": {"evil": 1}},
                                  {"document": "x" * 40000, "question": Q}])
def test_api_rejects_invalid_input(client, body):
    assert client.post("/api/compare", json=body).status_code == 422


def test_api_health_config_theory_archive_evidence(client):
    h = client.get("/api/health").json()
    assert all("key" not in p or p["key"] is None for p in h["providers"])
    assert client.get("/api/health/live").json() == {"ok": True}
    assert "0.2" in client.get("/api/config").json()["budgets"]
    assert client.post("/api/theory/audit", json={"errors": 3, "n": 50, "target": 0.2}).json()["decision"] == "safe"
    assert client.post("/api/theory/audit", json={"errors": "x"}).status_code == 422
    assert client.post("/api/theory/nesting", json={"c1": 0.9, "r1": 0.1, "ck": 0.5}).status_code == 422
    a = client.get("/api/benchmark/archive?budget=0.2&cap=3").json()
    assert a["kind"] == "archived_replay" and a["n_sources"] == 450
    assert client.get("/api/benchmark/archive?cap=9").status_code == 422
    assert len(client.get("/api/curated").json()["items"]) == 10
    ev = client.get("/api/evidence").json()
    assert any(x["path"] == "app/car.json" for x in ev["artifacts"])
    assert client.post("/api/runs/nope/cancel").status_code == 404


def test_api_extract_and_explain_validation(client):
    import fitz
    pdf = fitz.open()
    pdf.new_page().insert_text((72, 72), "The Calder Prize 2024 went to Ines Varga.")
    r = client.post("/api/extract", content=pdf.tobytes(), headers={"content-type": "application/pdf"}).json()
    assert r["text"] == "The Calder Prize 2024 went to Ines Varga." and r["pages"] == 1
    assert client.post("/api/extract", content=b"plain text", headers={"content-type": "text/plain"}).json()["text"] == "plain text"
    assert client.post("/api/extract", content=b"\xff\xfe\x00", headers={"content-type": "text/plain"}).status_code == 415
    assert client.post("/api/extract", content=b"", headers={"content-type": "text/plain"}).status_code == 422
    assert client.post("/api/explain", json={"document": "x"}).status_code == 422


def test_public_mode_hides_history_and_limits_load(client, monkeypatch):
    from choke import demo_api
    monkeypatch.setattr(demo_api, "PUBLIC", True)
    for path in ("/api/runs", "/api/runs.csv", "/api/runs.json", "/api/batches"):
        assert client.get(path).status_code == 403
    assert client.post("/api/benchmark/live", json={}).status_code == 403
    assert client.get("/api/config").json()["public"] is True
    monkeypatch.setattr(demo_api.S, "active", demo_api.MAX_ACTIVE)
    body = {"document": "Paris is the capital of France.", "question": "Capital of France?", "config": {"provider": "test"}}
    assert client.post("/api/compare", json=body).status_code == 429


def test_public_mode_drops_local_ollama(monkeypatch):
    from choke.providers import default_providers
    monkeypatch.setenv("CHOKE_PUBLIC", "1")
    assert set(default_providers()) == {"groq", "hf"}
    monkeypatch.delenv("CHOKE_PUBLIC")
    assert "ollama" in default_providers()


def test_chokebench_matches_released_scorer(client):
    import importlib.util
    spec = importlib.util.spec_from_file_location("cbs", "scripts/chokebench_score.py")
    cbs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cbs)
    rows = cbs.load("results/chokebench/chokebench_v1.jsonl")
    d = client.get("/api/chokebench").json()
    assert d["n_open"] == len(rows) == len(d["traces"])
    t = d["traces"][0]
    assert t["trace_id"] == rows[0]["trace_id"] and abs(sum(t["choke_posterior"]) - 1) < 1e-6
    assert all(lo <= v <= hi for v, lo, hi in zip(t["v"], t["v_lo"], t["v_hi"]))
    # posterior mode agrees with the scorer's own posterior (same seed and draws for the first trace)
    import numpy as np
    assert t["choke_step"] == int(np.argmax(cbs.posterior_choke(rows[0], np.random.default_rng(0)))) + 1
    loc = {r["key"]: r for r in d["localisers"]}
    assert loc["first_step"]["gain"] == 0.0 and loc["human_first_error"]["acc_human"] == 1.0


def test_paper_routes(client):
    for n in ("1", "2", "3"):
        assert client.get(f"/papers/{n}.pdf").headers["content-type"] == "application/pdf"
        assert client.get(f"/papers/{n}.png").content[:4] == b"\x89PNG"
    assert client.get("/teaser.png").content[:4] == b"\x89PNG"
    assert client.get("/papers/9.pdf").status_code == 404


def test_api_live_batch_records_every_item(client, monkeypatch):
    fake, _ = scripted(["It was completed in 1889."])
    monkeypatch.setattr(C, "generate", fake)
    b = client.post("/api/benchmark/live", json={"config": {"provider": "test"}, "ids": ["q01-arithmetic",
                                                                                         "q03-unanswerable"]}).json()
    for _ in range(100):
        st = client.get(f"/api/batches/{b['batch_id']}").json()
        if st["status"] != "running":
            break
        asyncio.run(asyncio.sleep(0.05))
    assert st["status"] == "completed" and len(st["runs"]) == 2
    assert st["summary"]["human_labelled"] == 0 and st["summary"]["choke_delivered_halluc"] is None


def test_non_answers_are_not_substantive():
    ok = {"complete": True, "score": 0.0}
    assert C.classify(gen("The document does not mention the cost of the renovation."), ok, 0.5) == "refusal"
    assert C.baseline_status(gen("I'm sorry, but the passage does not provide that information.")) == "delivered_refusal"
    partial = "Ines Varga won the prize. The document does not mention any prize money."
    assert C.classify(gen(partial), ok, 0.5) == "accepted"


def test_calculator_checks_written_out_arithmetic():
    from choke import arith
    doc = "The line opened with 14 stations. Four were closed. Two were added later."
    ans = "It has 14 (initial) - 4 (closed) + 2 (new) = 12 stations. So 12 - 2 = 9. Also 14 - 3 = 11."
    spans = [(0, 58), (59, 74), (75, 91)]
    r = arith.check(doc, ans, spans)
    assert [x["status"] for x in r["sentences"]] == ["ok", "wrong", "ungrounded"]   # 3 is not in the document
    assert r["wrong"][0]["value"] == 10
    assert arith.check(doc, "It had 14 stations.", [(0, 19)])["sentences"][0]["status"] is None
    assert arith.equations("(600 - 3 x 140) / 2 = 90")[0]["correct"]


def test_wrong_math_is_rejected_and_right_math_never_overrides_the_verifier():
    gen = Generation("x", "m", "stop", 1, 1, 1)
    ver = {"complete": True, "score": 0.99, "sentences": [{"start": 0, "end": 5, "text": "x", "risk": 0.99}]}
    ok = {"sentences": [{"start": 0, "end": 5, "status": "ok", "equations": []}], "wrong": []}
    assert C.classify(gen, ver, 0.86, ok) == "rejected_unsupported"
    assert C.classify(gen, {**ver, "score": 0.01}, 0.86, {"sentences": [], "wrong": [{"expression": "1 + 1 = 3"}]}) \
        == "arithmetic_error"


def test_repair_sends_flagged_sentences_back(monkeypatch):
    evs, calls = run_engine(monkeypatch, ["It was WRONG in 1925.", "It was completed in 1889."], cap=3, strategy="repair")
    assert evs[-1]["type"] == "choke_released" and evs[-1]["status"] == "released_gate_passed"
    m = calls[1]["messages"]
    assert m[:-2] == calls[0]["messages"] and m[-2] == {"role": "assistant", "content": "It was WRONG in 1925."}
    assert "It was WRONG in 1925." in m[-1]["content"] and "not supported" in m[-1]["content"]


def test_partial_answer_ships_labelled_partial(monkeypatch):
    part = "It was completed in 1889. The architect is not explicitly stated in the document."
    evs, calls = run_engine(monkeypatch, [part], cap=3)
    assert evs[-1]["status"] == "released_partial" and evs[-1]["attempt"] == 1 and len(calls) == 1
    assert C.is_non_answer("The document does not explicitly state the cost.")
