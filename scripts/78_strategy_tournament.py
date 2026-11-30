"""Stage 78 (CPU, ~10 min): strategy tournament for guaranteed generate-verify-retry loops (exploratory).

Data: Kaggle PRM run (Qwen2.5-1.5B-Instruct, 8 solutions per MATH-500 problem, gold-graded; checker = Math-Shepherd
PRM, risk s = 1 - weakest step). A chain is K = 4 attempts in a random order (5 orders per problem).
Every strategy is calibrated with the same Learn-then-Test rule (fixed sequence, Clopper-Pearson, delta split
over attempts, questions as the unit of evidence) on half the problems and measured on the other half, 50 splits.
A strategy is valid if its wrong-among-delivered rate exceeds eps in at most delta = 10% of splits.

  single      one bar for all attempts on s, calibrated on first answers (today's practice)
  CAR         a bar per attempt on s
  agree       a bar per attempt on s x 0.5 when the answer repeats an earlier attempt's answer
  posterior   a bar per attempt on a learned P(wrong | s, attempt, agreement count, best earlier s): logistic
              regression fitted on one part of the calibration half, bars set on the other part (cross-fitting,
              so validity is untouched). Theory: thresholding the posterior is the coverage-optimal rule.
  vote        posterior acceptance, but deliver the most common answer among attempts so far (ties: current)
  stop        posterior + early abstention: stop retrying when the fitted model gives the next attempt less than
              a 5% chance of being accepted and correct (saves calls; never changes what is delivered)

Metrics: violation rate, coverage (share answered), wrong among delivered, mean attempts (compute).
Output: results/tournament/{summary.json,summary.md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from choke import risk  # noqa: E402

K, N_SPLIT, EPS = 4, 50, (0.1, 0.15, 0.2, 0.3)
STOP_P = 0.05
DISCOUNT = 0.5
EXACT = True        # calibrate bars on one chain per question, so each question is one independent Bernoulli trial      # agreement discount of the "agree" strategy (sensitivity: --discount)


def load(path: Path) -> list:
    d = pd.read_json(path, lines=True)
    rows = []
    for pid, g in d.groupby("problem_id"):
        g = g.sort_values("k")
        s = 1 - g.prm_min.to_numpy()
        ans = [str(a) for a in g.answer.to_numpy()]
        cor = g.correct.to_numpy().astype(bool)
        valid = [a not in ("None", "", "nan") for a in ans]
        for seed in range(5):
            o = np.random.default_rng(seed).permutation(len(g))[:K]
            a = [ans[i] for i in o]
            n_agree = [sum(valid[o[k]] and a[k] == a[j] for j in range(k)) for k in range(K)]
            # vote: most common valid answer among attempts 0..k (ties -> current attempt's answer)
            vote_wrong = []
            for k in range(K):
                pool = [a[j] for j in range(k + 1) if valid[o[j]]]
                best = max(set(pool), key=lambda x: (pool.count(x), x == a[k])) if pool else a[k]
                ok = any(cor[o[j]] for j in range(k + 1) if a[j] == best) if pool else bool(cor[o[k]])
                vote_wrong.append(int(not ok))
            # fixed-compute baselines over all K samples of this chain
            pool = [a[j] for j in range(K) if valid[o[j]]]
            top = max(set(pool), key=pool.count) if pool else None
            plural_n = pool.count(top) if pool else 0
            plural_wrong = int(not any(cor[o[j]] for j in range(K) if a[j] == top)) if pool else 1
            votes_m = {}
            for m in (2, 3):                       # the same vote on fewer samples (less compute)
                pm = [a[j] for j in range(m) if valid[o[j]]]
                tm = max(set(pm), key=pm.count) if pm else None
                votes_m |= {f"vote{m}_score": 1 - (pm.count(tm) if pm else 0) / m,
                         f"vote{m}_wrong": int(not any(cor[o[j]] for j in range(m) if a[j] == tm)) if pm else 1}
            j_best = int(np.argmin(s[o]))
            rows.append({"q": pid, "base": str(pid).split("|")[-1], "chain": seed, "s": s[o], "h": (~cor[o]).astype(int),
                         "agree": np.array(n_agree), "vote_h": np.array(vote_wrong),
                         "vote_score": 1 - plural_n / K, "vote_wrong": plural_wrong,
                         "best_score": float(s[o][j_best]), "best_wrong": int(not cor[o][j_best]), **votes_m})
    return rows


def features(r: dict, k: int) -> np.ndarray:
    best_prev = r["s"][:k].min() if k else 1.0
    return np.array([1.0, r["s"][k], k, min(r["agree"][k], 2), best_prev, r["s"][k] * (r["agree"][k] > 0)])


def fit_logistic(X, y, iters=60, l2=1e-2) -> np.ndarray:
    w = np.zeros(X.shape[1])
    for _ in range(iters):                       # Newton steps
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + l2 * w
        Hm = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(w))
        w -= np.linalg.solve(Hm, g)
    return w


def matrices(rows, score, label="h") -> tuple:
    q = [r["q"] for r in rows]
    _, inv, cnt = np.unique(q, return_inverse=True, return_counts=True)
    S = np.array([[score(r, k) for k in range(K)] for r in rows])
    H = np.array([r[label] for r in rows])
    return S, H, np.stack([1.0 / cnt[inv], inv])


def deliver(S, H, w, taus, stop=None) -> tuple:
    acc, wrong, reach = np.zeros(len(S), bool), np.zeros(len(S), bool), np.ones(len(S), bool)
    calls = np.zeros(len(S))
    for k in range(K):
        calls += reach
        ok = reach & (S[:, k] < taus[k])
        acc |= ok
        wrong |= ok & (H[:, k] == 1)
        reach &= ~ok
        if stop is not None and k < K - 1:
            reach &= ~stop[:, k]
    wt = w[0]
    n = (wt * acc).sum()
    return ((wt * wrong).sum() / n if n else 0.0), float(n / wt.sum()), float((wt * calls).sum() / wt.sum())


def scalar_rule(cal, test, score, wrong, eps, calls=None) -> tuple:
    """One accept/abstain decision per question after all K samples (vote@K, best-of-K): LTT fixed sequence with an
    exact Clopper-Pearson bound on one chain per question, measured on every chain of the test questions."""
    sc = np.array([r[score] for r in cal])
    hc = np.array([r[wrong] for r in cal])
    bounds = [risk.cp_upper(int(hc[sc < t].sum()), int((sc < t).sum()), risk.DELTA) if (sc < t).sum() >= risk.MIN_PASS
              else np.nan for t in risk.TAUS]
    tau = risk.fixed_sequence(bounds, eps)
    q = [r["q"] for r in test]
    _, inv, cnt = np.unique(q, return_inverse=True, return_counts=True)
    wt = 1.0 / cnt[inv]
    acc = np.array([r[score] for r in test]) < tau
    wr = acc & (np.array([r[wrong] for r in test]) == 1)
    n = (wt * acc).sum()
    return ((wt * wr).sum() / n if n else 0.0), float(n / wt.sum()), float(calls or K)


def run_split(cal_all, test, eps, rng) -> dict:
    out = {}
    cal = [r for r in cal_all if r["chain"] == 0] if EXACT else cal_all   # one chain per question: exact bound
    out["vote@K"] = scalar_rule(cal, test, "vote_score", "vote_wrong", eps)
    out["best-of-K"] = scalar_rule(cal, test, "best_score", "best_wrong", eps)
    out["vote@2"] = scalar_rule(cal, test, "vote2_score", "vote2_wrong", eps, 2)
    out["vote@3"] = scalar_rule(cal, test, "vote3_score", "vote3_wrong", eps, 3)
    raw = lambda r, k: r["s"][k]  # noqa: E731
    Sc, Hc, wc = matrices(cal, raw)
    St, Ht, wt = matrices(test, raw)
    b = [risk.bound(wc, Hc[:, 0] == 1, Sc[:, 0] < t, risk.DELTA) for t in risk.TAUS]
    out["single"] = deliver(St, Ht, wt, [risk.fixed_sequence(b, eps)] * K)
    out["CAR"] = deliver(St, Ht, wt, risk.per_attempt_thresholds(Sc, Hc, wc, eps))
    agree = lambda r, k: r["s"][k] * ((1 - DISCOUNT) if r["agree"][k] else 1.0)  # noqa: E731
    Sc, Hc, wc = matrices(cal, agree)
    St, Ht, wt = matrices(test, agree)
    out["agree"] = deliver(St, Ht, wt, risk.per_attempt_thresholds(Sc, Hc, wc, eps))
    # posterior: cross-fit the model on part A of the calibration half, set bars on part B
    qs = sorted({r["q"] for r in cal})
    A = set(rng.permutation(qs)[: len(qs) // 2])
    fit_rows = [r for r in cal_all if r["q"] in A]           # fitting may use every chain; bars may not
    bar_rows = [r for r in cal if r["q"] not in A]
    X = np.array([features(r, k) for r in fit_rows for k in range(K)])
    y = np.array([r["h"][k] for r in fit_rows for k in range(K)])
    wv = fit_logistic(X, y)
    post = lambda r, k: float(1 / (1 + np.exp(-features(r, k) @ wv)))  # noqa: E731
    for name, label in (("posterior", "h"), ("vote", "vote_h")):
        Sc, Hc, wc = matrices(bar_rows, post, label)
        St, Ht, wt = matrices(test, post, label)
        taus = risk.per_attempt_thresholds(Sc, Hc, wc, eps)
        out[name] = deliver(St, Ht, wt, taus)
        if name == "posterior":
            # early stop: the model's chance that the next attempt is accepted and correct, from this attempt's
            # features as a proxy for the question's difficulty (label-free at deployment)
            stop = np.array([[(1 - post(r, k)) < STOP_P for k in range(K)] for r in test])
            out["stop"] = deliver(St, Ht, wt, taus, stop)
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default=str(ROOT / "results" / "inflation" / "prm_samples.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results" / "tournament"))
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--discount", type=float, default=DISCOUNT)
    ap.add_argument("--approx", action="store_true", help="old mode: calibrate on all chains with per-question weights")
    args = ap.parse_args()
    globals().update(K=args.k, DISCOUNT=args.discount, EXACT=not args.approx)
    rows = load(Path(args.samples))
    rng = np.random.default_rng(78)
    qs = sorted({r["base"] for r in rows})      # split on the underlying question, never on a generator's copy of it
    res = {}
    for eps in EPS:
        per = {}
        for _ in range(N_SPLIT):
            half = set(rng.permutation(qs)[: len(qs) // 2])
            r = run_split([x for x in rows if x["base"] in half], [x for x in rows if x["base"] not in half], eps, rng)
            for k, v in r.items():
                per.setdefault(k, []).append(v)
        base = np.array([c for _, c, _ in per["CAR"]])
        res[str(eps)] = {}
        for k, v in per.items():
            cov = np.array([c for _, c, _ in v])
            gain = cov - base
            boot = [gain[rng.integers(0, len(gain), len(gain))].mean() for _ in range(2000)]
            res[str(eps)][k] = {"violation_rate": float(np.mean([p > eps for p, _, _ in v])),
                                "wrong_delivered": float(np.mean([p for p, _, _ in v])), "coverage": float(cov.mean()),
                                "calls": float(np.mean([c for _, _, c in v])),
                                "coverage_gain_vs_CAR": [float(gain.mean()), *map(float, np.quantile(boot, [0.025, 0.975]))]}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = ["# Strategy tournament: guaranteed retry loops on MATH-500 (PRM checker, K = 4, 50 splits, delta 0.1)", "",
          "| eps | strategy | violation rate | wrong delivered | answered | calls | answered vs CAR [95% CI] |",
          "|---|---|---|---|---|---|---|"]
    for eps, x in res.items():
        for k, v in x.items():
            g = v["coverage_gain_vs_CAR"]
            md.append(f"| {eps} | {k} | {v['violation_rate']:.2f} | {v['wrong_delivered']:.3f} | {v['coverage']:.3f} | "
                      f"{v['calls']:.2f} | {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}] |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
