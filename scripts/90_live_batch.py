"""Run every curated question through the live A/B engine and record ALL outcomes (no filtering) as JSONL.

    python scripts/90_live_batch.py --provider ollama --model llama3.2:3b
    python scripts/90_live_batch.py --provider groq --model openai/gpt-oss-20b     (needs GROQ_API_KEY)

Writes results/live_demo/<UTC time>_<provider>_<model>.jsonl: one line per question with the full event trace.
Correctness is NOT judged here: label the runs against the reference answers in the dashboard (History tab)
or add labels by hand; unlabelled runs are never scored.
"""
import argparse
import asyncio
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from choke.compare import RunConfig, run_comparison  # noqa: E402
from choke.providers import check, default_providers  # noqa: E402
from choke.verifiers import Registry  # noqa: E402


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="ollama")
    ap.add_argument("--model", default="")
    ap.add_argument("--cap", type=int, default=3)
    ap.add_argument("--budget", default="0.2")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--minicheck", action="store_true")
    a = ap.parse_args()
    p = check(default_providers()[a.provider])
    if p.status != "ok":
        sys.exit(f"provider {a.provider}: {p.status} {p.detail}")
    cfg = RunConfig(provider=a.provider, model=a.model or p.default_model, cap=a.cap, budget=a.budget, seed=a.seed,
                    minicheck=a.minicheck).validate()
    items = json.loads((ROOT / "choke/assets/curated_questions.json").read_text(encoding="utf-8"))["items"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "results/live_demo" / f"{stamp}_{a.provider}_{re.sub(r'[^A-Za-z0-9.]+', '-', cfg.model)}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    reg = Registry()
    with out.open("w", encoding="utf-8") as f:
        for it in items:
            evs = [e async for e in run_comparison(cfg, p, reg, it["document"], it["question"])]
            base = next((e for e in evs if e["type"] == "baseline_released"), {})
            last = evs[-1]
            f.write(json.dumps({"curated_id": it["id"], "reference": it["reference"], "baseline_status": base.get("status"),
                                "baseline_text": base.get("text"), "choke_status": last.get("status", last["type"]),
                                "choke_text": last.get("text"), "attempts_used": last.get("attempts_used"),
                                "label_baseline": None, "label_choke": None, "events": evs}) + "\n")
            print(f"{it['id']:<20} baseline={base.get('status')!s:<22} choke={last.get('status', last['type'])}")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
