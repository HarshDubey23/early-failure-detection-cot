"""Stage 74 (CPU, ~1 min): Choke-Aware Restart (CAR), a hallucination budget that holds for a restart chain.

Finding (this repo, RAGTruth human labels): hallucination is decided by the question more than by the
generator. On the same source, P(h_b | h_a) = 0.47 vs P(h_b | clean_a) = 0.29. So the attempts of a restart
chain are correlated and Proposition 3's independence assumption breaks: a detector pass on a retry is less
trustworthy than one on a first attempt (15.9% vs 13.2% hallucinated at tau = 0.5).

CAR gives every attempt its own threshold tau_k, each chosen (fixed sequence, Clopper-Pearson at delta / K)
so that P(h | accepted at attempt k, attempts < k flagged) <= eps. The delivered rate is a mixture of the
per-attempt rates, so it stays <= eps for any chain length: the corrected restart law.

Baselines, one tau for every attempt:
  answer-level   calibrated on single answers (how guardrail thresholds are calibrated today)
  chain-level    calibrated on the delivered rate of the chain itself

Evaluation: leave one generator out (the held-out generator answers first, the other five are fallbacks;
calibration never sees it), and in distribution (random halves of sources).

Output: results/car/{logo.csv,in_distribution.csv,summary.md}, app/car.json (the shipped calibration: chain-level,
i.e. the loop-level bar, since round 4; it was same-data CAR before)
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("rc71", ROOT / "scripts" / "71_risk_control.py")
rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rc)
sys.path.insert(0, str(ROOT))
from choke import risk  # noqa: E402

OUT = ROOT / "results" / "car"
K = 3


def build_chains(df: pd.DataFrame, first: list, pool: list) -> tuple:
    """Every chain per source: a first model from `first`, then K-1 ordered fallbacks from `pool`.
    Returns scores (n, K), labels (n, K), weights (n,) so that every source counts once."""
    S, H, src = [], [], []
    for sid, g in df.groupby("source_id"):
        m = dict(zip(g.model, zip(g.score, g.halluc)))
        for f in first:
            if f not in m:
                continue
            for fb in itertools.permutations([x for x in pool if x != f and x in m], K - 1):
                seq = [m[f]] + [m[x] for x in fb]
                S.append([a for a, _ in seq])
                H.append([b for _, b in seq])
                src.append(sid)
    _, inv, cnt = np.unique(src, return_inverse=True, return_counts=True)
    return np.array(S), np.array(H), np.stack([1.0 / cnt[inv], inv])   # row 0: weight, row 1: source index


deliver, bound = risk.deliver, risk.bound


def calibrate_car(S, H, w, eps, tau0=None) -> list:
    return risk.per_attempt_thresholds(S, H, w, eps, rc.DELTA, tau0)


def calibrate_chain(S, H, w, eps) -> list:
    return risk.loop_threshold(S, H, w, eps, rc.DELTA)


def calibrate_car_folds(S, H, w, eps, rng) -> list:
    """Prop. 4 version: sources split into K disjoint folds, tau_k set on fold k's chains that reach attempt k."""
    q = w[1].astype(int)
    fold = rng.permutation(q.max() + 1) % K
    taus, reach = [], np.ones(len(S), bool)
    for k in range(K):
        m = reach & (fold[q] == k)
        taus.append(rc.fixed_sequence(np.array([bound(w, H[:, k] == 1, m & (S[:, k] < c), rc.DELTA / K)
                                                for c in rc.TAUS]), eps))
        reach &= S[:, k] >= taus[-1]
    return taus


def exact(df, models, reps=200) -> pd.DataFrame:
    """Exact-population check: the sources (all chains of each) are the population; calibration sets of half the
    sources are drawn i.i.d. with replacement; the population's delivered rate at the chosen thresholds is exact."""
    rng = np.random.default_rng(741)
    srcs = df.source_id.unique()
    S, H, w = build_chains(df, models, models)
    rows = []
    for _ in range(reps):
        pick = rng.choice(srcs, len(srcs) // 2)
        cal = pd.concat([df[df.source_id == s].assign(source_id=i) for i, s in enumerate(pick)])
        Sc, Hc, wc = build_chains(cal, models, models)
        for eps in rc.EPS:
            pol = policies(cal, Sc, Hc, wc, eps)
            pol["CAR (folds)"] = calibrate_car_folds(Sc, Hc, wc, eps, rng)
            for name, taus in pol.items():
                ev = evaluate(S, H, w, taus)
                rows.append({"eps": eps, "method": name, **ev, "violation": int(ev["pi"] > eps)})
    return pd.DataFrame(rows)


def evaluate(S, H, w, taus) -> dict:
    w = w[0]
    acc, h, calls = deliver(S, H, taus)
    n = (w * acc).sum()
    return {"pi": float((w * h).sum() / n) if n else 0.0, "coverage": float(n / w.sum()),
            "calls": float((w * calls).sum() / w.sum()), "taus": "/".join(f"{t:.2f}" for t in taus)}


def policies(cal, Sc, Hc, wc, eps) -> dict:
    return {"answer-level": [rc.choose_cp(cal.score.to_numpy(), cal.halluc.to_numpy(), eps)] * K,
            "chain-level": calibrate_chain(Sc, Hc, wc, eps), "CAR": calibrate_car(Sc, Hc, wc, eps)}


def main() -> None:
    global OUT
    # optional argv[1]: another detector's scores (e.g. scores_minicheck.csv); results then go to their own folder
    scores = sys.argv[1] if len(sys.argv) > 1 else "scores.csv"
    if scores != "scores.csv":
        OUT = ROOT / "results" / f"car_{Path(scores).stem.replace('scores_', '')}"
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "results" / "riskcontrol" / scores)
    models = sorted(df.model.unique())
    rows = []
    rng = np.random.default_rng(74)
    for t in models:
        others = [m for m in models if m != t]
        cal = df[df.model != t]
        Sc, Hc, wc = build_chains(cal, others, others)
        St, Ht, wt = build_chains(df, [t], models)
        for eps in rc.EPS:
            pol = policies(cal, Sc, Hc, wc, eps)
            # CAR+shift: the new generator's first-attempt threshold from its UNLABELLED scores (stage 71 law)
            tau0 = risk.law_threshold(cal.score.to_numpy(), cal.halluc.to_numpy(),
                                      df[df.model == t].score.to_numpy(), eps, rng)
            pol["CAR+shift"] = calibrate_car(Sc, Hc, wc, eps, tau0)
            for name, taus in pol.items():
                ev = evaluate(St, Ht, wt, taus)
                rows.append({"target": t, "eps": eps, "method": name, **ev, "violation": int(ev["pi"] > eps)})
    logo = pd.DataFrame(rows)
    logo.to_csv(OUT / "logo.csv", index=False)

    rng = np.random.default_rng(74)
    srcs = df.source_id.unique()
    ind = []
    for _ in range(50):
        half = set(rng.permutation(srcs)[: len(srcs) // 2])
        cal, test = df[df.source_id.isin(half)], df[~df.source_id.isin(half)]
        Sc, Hc, wc = build_chains(cal, models, models)
        St, Ht, wt = build_chains(test, models, models)
        for eps in rc.EPS:
            for name, taus in policies(cal, Sc, Hc, wc, eps).items():
                ev = evaluate(St, Ht, wt, taus)
                ind.append({"eps": eps, "method": name, **ev, "violation": int(ev["pi"] > eps)})
    ind = pd.DataFrame(ind)
    ind.to_csv(OUT / "in_distribution.csv", index=False)

    a = logo.groupby(["method", "eps"]).agg(violations_of_6=("violation", "sum"), mean_pi=("pi", "mean"),
                                            worst_pi=("pi", "max"), coverage=("coverage", "mean"),
                                            calls=("calls", "mean")).reset_index()
    b = ind.groupby(["method", "eps"]).agg(violation_rate=("violation", "mean"), mean_pi=("pi", "mean"),
                                           coverage=("coverage", "mean"), calls=("calls", "mean")).reset_index()
    md = ["# Choke-Aware Restart: a hallucination budget for a restart chain (exploratory)", "",
          f"RAGTruth human labels, detector LettuceDetect-base, chains of K = {K}, delta = {rc.DELTA}.", "",
          "## Leave one generator out (held-out generator answers first)", "", a.to_markdown(index=False, floatfmt=".3f"),
          "", "## In distribution (50 random source halves)", "", b.to_markdown(index=False, floatfmt=".3f")]
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    S, H, w = build_chains(df, models, models)
    # label-free failure correlation between generators (detector flags on the same question), for fallback order
    flags = df.assign(f=(df.score >= 0.5).astype(int)).pivot_table(index="source_id", columns="model", values="f")
    corr = {a: {b: float(flags[b][flags[a] == 1].mean()) for b in models if b != a} for a in models}
    car = {"K": K, "delta": rc.DELTA, "corr": corr, "budgets": {},
           "calibration_scores": df[["score", "halluc"]].round(4).values.tolist()}
    for eps in rc.EPS:
        # shipped: the loop-level bar (paper 2, Prop. 3 applied to the chain), not same-data CAR (round 4)
        taus = calibrate_chain(S, H, w, eps)
        car["budgets"][str(eps)] = {"taus": taus, **{k: v for k, v in evaluate(S, H, w, taus).items() if k != "taus"}}
        # what the app may quote: held-out numbers (calibrate on one half of the sources, measure on the other)
        h = ind[(ind.method == "chain-level") & (ind.eps == eps)]
        car["budgets"][str(eps)].update({"heldout_pi": float(h.pi.mean()), "heldout_coverage": float(h.coverage.mean()),
                                         "heldout_violation_rate": float(h.violation.mean()), "heldout_splits": int(len(h))})
    if scores == "scores.csv":      # the app ships the LettuceDetect calibration
        (ROOT / "app" / "car.json").write_text(json.dumps(car, indent=2), encoding="utf-8")
    if os.environ.get("CAR_SKIP_EXACT"):      # the exact step needs more memory than some containers have
        return
    ex = exact(df, models)
    ex.to_csv(OUT / "exact.csv", index=False)
    e = ex.groupby(["method", "eps"]).agg(p_violation=("violation", "mean"), mean_pi=("pi", "mean"),
                                          coverage=("coverage", "mean"), calls=("calls", "mean")).reset_index()
    md += ["", "## Exact population (200 i.i.d. calibration draws of half the sources; exact delivered rate)", "",
           e.to_markdown(index=False, floatfmt=".3f")]
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(a.to_string(), "\n\n", b.to_string(), "\n\n", json.dumps(car, indent=1))


if __name__ == "__main__":
    main()
