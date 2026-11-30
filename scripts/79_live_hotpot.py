"""Stage 79: live HotpotQA answers for the pre-registered experiment (results/live_hotpot/PREREGISTRATION.md).

    python scripts/79_live_hotpot.py collect --model allam-2-7b        # Groq; resumable; respects rate limits
    python scripts/79_live_hotpot.py collect --model openai/gpt-oss-20b
    python scripts/79_live_hotpot.py score                              # LettuceDetect risk + gold correctness

Needs LLM_API_KEY (Groq). Output: results/live_hotpot/raw.<model>.jsonl, results/live_hotpot/samples.jsonl
(the columns stage 78 reads: problem_id, k, answer, correct, prm_min = 1 - risk, generator).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "live_hotpot"
DATA = ROOT / "data" / "external" / "hotpotqa" / "sample200.jsonl"
M = 4
REFUSAL = "unable to answer"


def prompt(r: dict) -> str:
    ps = "\n\n".join(f"[{p['title']}] {p['text']}" for p in r["passages"])
    return (f"Passages:\n{ps}\n\nQuestion: {r['question']}\n\nAnswer with only the short answer (a few words), using "
            f"only the passages. If the passages do not contain the answer, reply exactly: Unable to answer")


def norm(s: str) -> str:
    s = str(s).lower()
    s = "".join(c for c in s if c not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(a: str, b: str) -> float:
    x, y = norm(a).split(), norm(b).split()
    common = sum((Counter(x) & Counter(y)).values())
    if not x or not y or not common:
        return 0.0
    p, r = common / len(x), common / len(y)
    return 2 * p * r / (p + r)


def correct(answer: str, gold: str) -> bool:
    return bool(norm(gold)) and (norm(gold) in norm(answer) or f1(answer, gold) >= 0.6)


def collect(model: str) -> None:
    key = os.environ["LLM_API_KEY"]
    path = OUT / f"raw.{model.replace('/', '_')}.jsonl"
    done = set()
    if path.exists():
        done = {(json.loads(line)["id"], json.loads(line)["k"]) for line in open(path, encoding="utf-8")}
    rows = [json.loads(line) for line in open(DATA, encoding="utf-8")]
    body = {"model": model, "temperature": 0.7, "top_p": 0.95,
            "max_tokens": 600 if "gpt-oss" in model else 120}
    if "gpt-oss" in model:
        body["reasoning_effort"] = "low"
    if "qwen3" in model:
        body["reasoning_effort"] = "none"   # thinking off, so the 120-token answer budget is not spent on it
    with open(path, "a", encoding="utf-8") as f, httpx.Client(timeout=120) as c:
        for r in rows:
            for k in range(M):
                if (r["id"], k) in done:
                    continue
                for attempt in range(30):
                    try:
                        resp = c.post("https://api.groq.com/openai/v1/chat/completions",
                                      headers={"Authorization": f"Bearer {key}"},
                                      json={**body, "messages": [{"role": "user", "content": prompt(r)}]})
                    except httpx.TransportError:         # network drop: wait and retry the same call
                        time.sleep(30)
                        continue
                    if resp.status_code == 429:          # rate limited: wait as told, then retry
                        time.sleep(float(resp.headers.get("retry-after", 20)) + 1)
                        continue
                    resp.raise_for_status()
                    break
                else:
                    raise SystemExit("rate limited too long; rerun later to resume")
                text = (resp.json()["choices"][0]["message"]["content"] or "").split("</think>")[-1].strip()
                f.write(json.dumps({"id": r["id"], "k": k, "model": model, "answer": text}) + "\n")
                f.flush()
            print(model, r["id"], flush=True)


def score() -> None:
    from src.recovery.engine import LettuceDetector
    det = LettuceDetector(json.loads((ROOT / "app" / "calibration.json").read_text())["detector"], device="cpu",
                          batch_size=1)
    qs = {json.loads(line)["id"]: json.loads(line) for line in open(DATA, encoding="utf-8")}
    out = open(OUT / "samples.jsonl", "w", encoding="utf-8")
    for f in sorted(OUT.glob("raw.*.jsonl")):
        for line in open(f, encoding="utf-8"):
            x = json.loads(line)
            r = qs[x["id"]]
            ans = x["answer"]
            if not ans or REFUSAL in ans.lower():
                risk = 1.0
            else:
                risk = max(det.score(prompt(r), ans)["sent_scores"] or [1.0])
            out.write(json.dumps({"problem_id": f"{x['model']}|{x['id']}", "generator": x["model"], "k": x["k"],
                                  "answer": norm(ans), "correct": correct(ans, r["answer"]),
                                  "prm_min": 1 - float(risk), "risk": float(risk)}) + "\n")
    out.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "score"])
    ap.add_argument("--model")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    collect(a.model) if a.cmd == "collect" else score()


if __name__ == "__main__":
    main()
