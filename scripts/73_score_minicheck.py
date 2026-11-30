"""Stage 73 (CPU): score the same RAGTruth test responses with MiniCheck-RoBERTa-Large (Tang et al., 2024), a
leading open fact-checker, so stage 72 can compare the guard's detector with a competitor on identical,
human-labelled answers.

MiniCheck's own procedure: split the document into chunks; a response sentence's support is its highest
P(supported) over chunks; the response's hallucination score is 1 - its least-supported sentence.
Refusals ("Unable to answer ...") score 0, since they make no claim (RAGTruth does not label them).
Resumable.

    python scripts/73_score_minicheck.py
Output: results/riskcontrol/scores_minicheck.csv (same columns as stage 70's scores.csv)
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.recovery import ragtruth as rt  # noqa: E402

OUT = ROOT / "results" / "riskcontrol" / "scores_minicheck.csv"
FIELDS = ["response_id", "source_id", "model", "task", "halluc", "score", "n_sent"]
MODEL = "lytang/MiniCheck-RoBERTa-Large"
CHUNK_WORDS = 300  # + a claim sentence stays under RoBERTa's 512 tokens


def chunks(doc: str) -> list:
    w = doc.split()
    return [" ".join(w[i:i + CHUNK_WORDS]) for i in range(0, max(len(w), 1), CHUNK_WORDS)]


class MiniCheck:
    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(self.dev).eval()

    def support(self, pairs: list, bs: int = 16) -> list:
        out = []
        for s in range(0, len(pairs), bs):
            docs, claims = zip(*pairs[s: s + bs])
            enc = self.tok(list(docs), list(claims), truncation="only_first", max_length=512, padding=True,
                           return_tensors="pt")
            with self.torch.no_grad():
                out += self.torch.softmax(self.model(**enc.to(self.dev)).logits, -1)[:, 1].tolist()
        return out

    def score(self, doc: str, response: str) -> tuple:
        """(hallucination score, number of sentences)."""
        if rt.is_refusal(response):
            return 0.0, 0
        sents = [response[a:b].strip() for a, b in rt.sentence_spans(response)]
        sents = [s for s in sents if len(s.split()) >= 3]   # headings / bullets markers carry no claim
        if not sents:
            return 0.0, 0
        ch = chunks(doc)
        p = self.support([(c, s) for s in sents for c in ch])
        per_sent = [max(p[i * len(ch):(i + 1) * len(ch)]) for i in range(len(sents))]
        return 1 - min(per_sent), len(sents)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ragtruth", default="data/external/RAGTruth")
    ap.add_argument("--limit", type=int, default=0, help="score only this many (smoke test); 0 = all")
    args = ap.parse_args()
    mc = MiniCheck()
    resp, src = rt.load(args.ragtruth)
    todo = [r for r in resp if r["split"] == "test" and r["quality"] == "good"]
    done = {row["response_id"] for row in csv.DictReader(open(OUT, encoding="utf-8"))} if OUT.exists() else set()
    todo = [r for r in todo if str(r["id"]) not in done][: args.limit or None]
    new = not OUT.exists()
    with open(OUT, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for i, r in enumerate(todo):
            s_ = src[r["source_id"]]
            q = rt.question_text(s_)
            doc = (f"{q}\n" if q else "") + str(rt.context_text(s_))
            score, n = mc.score(doc, r["response"])
            w.writerow({"response_id": r["id"], "source_id": r["source_id"], "model": r["model"],
                        "task": s_["task_type"], "halluc": int(len(r["labels"]) > 0), "score": round(score, 4),
                        "n_sent": n})
            if i % 25 == 0:
                f.flush()
                print(f"{i + 1}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
