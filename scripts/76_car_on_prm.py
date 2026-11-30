"""Stage 76 (CPU, ~2 min): does attempt-indexed risk control (CAR) keep its budget in a second domain?

Data: the Kaggle PRM run (Qwen2.5-1.5B-Instruct, 8 solutions per MATH-500 problem, graded against gold; checker =
Math-Shepherd PRM, risk = 1 - weakest step). Chains of K = 3 attempts per problem (5 random orders). Calibrate on
half the problems, measure on the other half, 50 splits, delta = 0.1.

  single bar   one threshold for every attempt, calibrated on first answers (today's practice)
  CAR          one threshold per attempt (choke.risk.per_attempt_thresholds)

A method violates when the wrong-answer rate among delivered answers exceeds the budget eps; a valid method
violates in at most delta = 10% of splits.

Input: results/inflation/prm_samples.jsonl   Output: results/inflation/car_on_prm.{csv,md}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from choke import risk  # noqa: E402

K = 3


def chains(df: pd.DataFrame) -> tuple:
    S, H, q = [], [], []
    for pid, g in df.groupby("problem_id"):
        g = g.sort_values("k")
        for seed in range(5):
            o = np.random.default_rng(seed).permutation(len(g))[:K]
            S.append(1 - g.prm_min.to_numpy()[o])
            H.append((~g.correct.to_numpy()[o]).astype(int))
            q.append(pid)
    _, inv, cnt = np.unique(q, return_inverse=True, return_counts=True)
    return np.array(S), np.array(H), np.stack([1.0 / cnt[inv], inv])


def single(S, H, w, eps) -> list:
    b = [risk.bound(w, H[:, 0] == 1, S[:, 0] < t, risk.DELTA) for t in risk.TAUS]
    return [risk.fixed_sequence(b, eps)] * K


def evaluate(S, H, w, taus) -> tuple:
    acc, h, _ = risk.deliver(S, H, taus)
    wt = w[0]
    n = (wt * acc).sum()
    return ((wt * h).sum() / n if n else 0.0), n / wt.sum()


def main() -> None:
    d = pd.read_json(ROOT / "results" / "inflation" / "prm_samples.jsonl", lines=True)
    rng = np.random.default_rng(7)
    pids = d.problem_id.unique()
    rows = []
    for _ in range(50):
        half = set(rng.permutation(pids)[: len(pids) // 2])
        Sc, Hc, wc = chains(d[d.problem_id.isin(half)])
        St, Ht, wt = chains(d[~d.problem_id.isin(half)])
        for eps in (0.1, 0.15, 0.2, 0.3):
            for name, taus in (("single bar", single(Sc, Hc, wc, eps)), ("CAR", risk.per_attempt_thresholds(Sc, Hc, wc, eps))):
                pi, cov = evaluate(St, Ht, wt, taus)
                rows.append({"method": name, "eps": eps, "wrong_delivered": pi, "coverage": cov, "violation": pi > eps})
    r = pd.DataFrame(rows)
    out = ROOT / "results" / "inflation"
    r.to_csv(out / "car_on_prm.csv", index=False)
    t = r.groupby(["method", "eps"]).agg(violation_rate=("violation", "mean"), wrong_delivered=("wrong_delivered", "mean"),
                                         coverage=("coverage", "mean")).reset_index()
    (out / "car_on_prm.md").write_text("# CAR on math with a PRM checker (50 problem-halves, delta 0.1)\n\n"
                                       + t.to_markdown(index=False, floatfmt=".3f") + "\n", encoding="utf-8")
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
