"""Stage 70 (CPU, ~1 h): score every human-labelled RAGTruth test response with detector D.

Stage 33 scored only Llama-2-7B drafts. The risk-control study (stage 71) needs labelled responses
from several generators, so that a threshold calibrated on some generators can be tested on one it
has never seen. This stage runs LettuceDetect-base (detector D) on all `quality == good` test
responses of the six RAGTruth generators and stores, per response, the highest sentence score and
the human label (any annotated span = hallucinated).

Resumable: rows already in the output are skipped.

    python scripts/70_score_ragtruth_models.py --ragtruth data/external/RAGTruth
Output: results/riskcontrol/scores.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.recovery import ragtruth as rt  # noqa: E402
from src.recovery.engine import LettuceDetector  # noqa: E402

OUT = ROOT / "results" / "riskcontrol" / "scores.csv"
FIELDS = ["response_id", "source_id", "model", "task", "halluc", "score", "n_sent"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ragtruth", default="data/external/RAGTruth")
    ap.add_argument("--detector", default="KRLabsOrg/lettucedect-base-modernbert-en-v1")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    resp, src = rt.load(args.ragtruth)
    todo = [r for r in resp if r["split"] == "test" and r["quality"] == "good"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        done = {row["response_id"] for row in csv.DictReader(open(OUT, encoding="utf-8"))}
    todo = [r for r in todo if str(r["id"]) not in done]
    print(f"{len(done)} already scored, {len(todo)} to go", flush=True)

    det = LettuceDetector(args.detector, device="cpu", batch_size=args.batch)
    new = not OUT.exists()
    with open(OUT, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for s in range(0, len(todo), 64):
            chunk = todo[s: s + 64]
            out = det.score_batch([{"prompt": src[r["source_id"]]["prompt"], "text": r["response"]} for r in chunk])
            for r, o in zip(chunk, out):
                w.writerow({"response_id": r["id"], "source_id": r["source_id"], "model": r["model"],
                            "task": src[r["source_id"]]["task_type"], "halluc": int(len(r["labels"]) > 0),
                            "score": max(o["sent_scores"] or [0.0]), "n_sent": o["n_sent"]})
            f.flush()
            print(f"{s + len(chunk)}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
