"""Live integration smoke test: a real provider (local Ollama, or Groq with GROQ_API_KEY) and real LettuceDetect.
No test doubles. Opt-in: CHOKE_LIVE=1. Asserts only on structure and invariants, never on what the model says."""
import asyncio
import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("CHOKE_LIVE") != "1", reason="set CHOKE_LIVE=1 for live smoke tests")


def test_live_comparison_end_to_end():
    from choke.compare import RunConfig, run_comparison
    from choke.providers import check, default_providers
    from choke.verifiers import Registry
    ps = {n: check(p) for n, p in default_providers().items()}
    p = next((p for p in ps.values() if p.status == "ok" and p.default_model in p.available), None)
    if p is None:
        pytest.skip(f"no live provider serving its default model: {[(x.name, x.status, x.detail) for x in ps.values()]}")
    doc = "The Harlow Valley rail line opened in 1911 with 14 stations. In 1938 four stations were closed."
    cfg = RunConfig(provider=p.name, model=p.default_model, cap=2, max_tokens=256)

    async def go():
        return [e async for e in run_comparison(cfg, p, Registry(), doc, "How many stations were there in 1939?")]
    evs = asyncio.run(go())
    types = [e["type"] for e in evs]
    assert types[0] == "run_started" and "baseline_released" in types
    assert types[-1] in ("choke_released", "abstained", "choke_failed")
    gen = next(e for e in evs if e["type"] in ("generation_completed", "generation_failed"))
    if gen["type"] == "generation_completed":
        assert gen["latency_ms"] > 0 and gen["completion_tokens"] is not None
    ver = [e for e in evs if e["type"] == "verification_completed"]
    for v in ver:
        assert v["model_id"].startswith("KRLabsOrg/lettucedect") and (v["score"] is None or 0 <= v["score"] <= 1)
    if types[-1] == "choke_released":
        assert ver and ver[-1]["complete"] and ver[-1]["score"] < evs[0]["threshold"]["threshold"]
