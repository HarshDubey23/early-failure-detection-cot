"""Stage 81 (CPU, ~5 min per run): certified consistency. Do agreement (self-consistency) and a checker combine into
a better certified answer than either alone, and can the loop stop early without losing the guarantee?

Per chain of K samples (5 random orders of a question's samples), after the first k samples (k = 2..K):
  plurality answer (ties: the lower checker risk), its vote share, the lowest checker risk among its samples, and the
  share of distinct answers. The delivered answer is always the plurality answer; it is wrong if no sample with that
  answer is correct.

Rules, all calibrated by Learn-then-Test (fixed sequence, exact Clopper-Pearson) on ONE chain per question, 50 random
halves of the questions, delta = 0.1, and measured on every chain of the held-out half:
  vote@k        accept if 1 - vote share < tau                              (k calls)
  check@k       accept the plurality answer if its lowest checker risk < tau  (k calls)
  combo@k       accept if a cross-fitted logistic P(wrong | share, risk, distinct) < tau   (k calls)
  adaptive      at k = 2..K, accept as soon as the combo posterior for the first k samples is below that k's bar
                (one bar per k, calibrated attempt by attempt as in stage 74); calls = k at acceptance, K if none

Output: results/certified_consistency/<run>/{summary.json,summary.md}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from choke import risk  # noqa: E402

K, N_SPLIT, EPS = 4, 50, (0.1, 0.15, 0.2, 0.3)
INVALID = ("None", "", "nan", "unable to answer")


def prefix_stats(a, s, cor, k) -> tuple:
    """(features, wrong) of the plurality answer among the first k samples."""
    groups = {}
    for j in range(k):
        if a[j] not in INVALID:
            groups.setdefault(a[j], []).append(j)
    if not groups:
        return np.array([0.0, 1.0, 1.0]), 1
    top = min(groups, key=lambda x: (-len(groups[x]), min(s[j] for j in groups[x])))
    share = len(groups[top]) / k
    risk_top = min(s[j] for j in groups[top])
    distinct = len(groups) / k
    wrong = int(not any(cor[j] for j in groups[top]))
    return np.array([share, risk_top, distinct]), wrong


def load(path: Path) -> list:
    d = pd.read_json(path, lines=True)
    rows = []
    for pid, g in d.groupby("problem_id"):
        g = g.sort_values("k")
        s_all = 1 - g.prm_min.to_numpy()
        a_all = [str(x) for x in g.answer.to_numpy()]
        c_all = g.correct.to_numpy().astype(bool)
        for seed in range(5):
            o = np.random.default_rng(seed).permutation(len(g))[:K]
            a, s, c = [a_all[i] for i in o], s_all[o], c_all[o]
            F, W = zip(*(prefix_stats(a, s, c, k) for k in range(1, K + 1)))
            rows.append({"q": pid, "base": str(pid).split("|")[-1], "chain": seed, "F": np.array(F), "W": np.array(W)})
    return rows


def fit_logistic(X, y, iters=60, l2=1e-2) -> np.ndarray:
    X = np.c_[np.ones(len(X)), X]
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        Hm = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(w))
        w -= np.linalg.solve(Hm, X.T @ (p - y) + l2 * w)
    return w


def post(w, F) -> np.ndarray:
    return 1 / (1 + np.exp(-(np.c_[np.ones(len(F)), F] @ w)))


def ltt(score, wrong, eps) -> float:
    b = [risk.cp_upper(int(wrong[score < t].sum()), int((score < t).sum()), risk.DELTA)
         if (score < t).sum() >= risk.MIN_PASS else np.nan for t in risk.TAUS]
    return risk.fixed_sequence(b, eps)


def measure(acc, wrong, calls, q) -> tuple:
    _, inv, cnt = np.unique(q, return_inverse=True, return_counts=True)
    wt = 1.0 / cnt[inv]
    n = (wt * acc).sum()
    return ((wt * (acc & (wrong == 1))).sum() / n if n else 0.0), float(n / wt.sum()), float((wt * calls).sum() / wt.sum())


def run_split(cal_all, test, eps, rng, pop=None) -> dict:
    """Calibrate on cal_all, measure on test; with pop, measure on pop instead (all questions: a less noisy
    proxy for the population risk at the chosen thresholds, used for the second violation rate)."""
    if pop is not None:
        test = pop
    cal = [r for r in cal_all if r["chain"] == 0]
    qs = sorted({r["q"] for r in cal})
    A = set(rng.permutation(qs)[: len(qs) // 2])
    fit = [r for r in cal_all if r["q"] in A]
    bars = [r for r in cal if r["q"] not in A]
    qt = np.array([r["q"] for r in test])
    out = {}
    models = {}
    for k in range(2, K + 1):
        i = k - 1
        Fc, Wc = np.array([r["F"][i] for r in cal]), np.array([r["W"][i] for r in cal])
        Ft, Wt = np.array([r["F"][i] for r in test]), np.array([r["W"][i] for r in test])
        for name, col in (("vote", 0), ("check", 1)):
            sc = 1 - Fc[:, 0] if col == 0 else Fc[:, 1]
            st = 1 - Ft[:, 0] if col == 0 else Ft[:, 1]
            out[f"{name}@{k}"] = measure(st < ltt(sc, Wc, eps), Wt, np.full(len(test), k), qt)
        w = fit_logistic(np.array([r["F"][i] for r in fit]), np.array([r["W"][i] for r in fit]))
        models[k] = w
        Fb, Wb = np.array([r["F"][i] for r in bars]), np.array([r["W"][i] for r in bars])
        out[f"combo@{k}"] = measure(post(w, Ft) < ltt(post(w, Fb), Wb, eps), Wt, np.full(len(test), k), qt)
    # adaptive: per-k bars, calibrated sequentially on the questions not yet accepted
    S = np.array([[post(models[k], r["F"][k - 1][None])[0] for k in range(2, K + 1)] for r in bars])
    Wm = np.array([[r["W"][k - 1] for k in range(2, K + 1)] for r in bars])
    q_b = np.array([r["q"] for r in bars])
    _, inv, _ = np.unique(q_b, return_inverse=True, return_counts=True)
    taus = risk.per_attempt_thresholds(S, Wm, np.stack([np.ones(len(bars)), inv]), eps)
    St = np.array([[post(models[k], r["F"][k - 1][None])[0] for k in range(2, K + 1)] for r in test])
    Wtm = np.array([[r["W"][k - 1] for k in range(2, K + 1)] for r in test])
    acc, wrong, calls, reach = (np.zeros(len(test), bool), np.zeros(len(test), int), np.full(len(test), float(K)),
                                np.ones(len(test), bool))
    for j, k in enumerate(range(2, K + 1)):
        ok = reach & (St[:, j] < taus[j])
        acc |= ok
        wrong = np.where(ok, Wtm[:, j], wrong)
        calls = np.where(ok, k, calls)
        reach &= ~ok
    out["adaptive"] = measure(acc, wrong, calls, qt)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = load(Path(args.samples))
    rng = np.random.default_rng(81)
    qs = sorted({r["base"] for r in rows})
    res = {}
    for eps in EPS:
        per = {}
        for _ in range(N_SPLIT):
            half = set(rng.permutation(qs)[: len(qs) // 2])
            cal, test = [x for x in rows if x["base"] in half], [x for x in rows if x["base"] not in half]
            state = rng.bit_generator.state
            r = run_split(cal, test, eps, rng)
            rng.bit_generator.state = state  # same fit/bar halves for the population measure
            r_pop = run_split(cal, test, eps, rng, pop=rows)
            for k, v in r.items():
                per.setdefault(k, []).append(v + (r_pop[k][0],))
        res[str(eps)] = {k: {"violation_rate": float(np.mean([p > eps for p, *_ in v])),
                             "violation_rate_alldata": float(np.mean([v_[3] > eps for v_ in v])),
                             "wrong_delivered": float(np.mean([p for p, *_ in v])),
                             "coverage": float(np.mean([c for _, c, *_ in v])), "calls": float(np.mean([c for _, _, c, _ in v])),
                             "coverage_sd": float(np.std([c for _, c, *_ in v]))} for k, v in per.items()}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = ["| eps | rule | violation rate (test half) | violation rate (all data) | wrong delivered | answered | calls |",
          "|---|---|---|---|---|---|---|"]
    for eps, x in res.items():
        for k, v in x.items():
            md.append(f"| {eps} | {k} | {v['violation_rate']:.2f} | {v['violation_rate_alldata']:.2f} | {v['wrong_delivered']:.3f} | {v['coverage']:.3f} | {v['calls']:.2f} |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
