"""Stage 77 (CPU, ~10 min): value-conditioned acceptance. Do a retry loop's own rejected attempts tell us how hard
the question is, and does conditioning the acceptance bar on that make a guaranteed loop answer more?

Idea (this repo's framework): every retry is a fresh sample from the empty prefix, i.e. a counterfactual resample
of v0 = P(correct | question). The attempts a loop has already paid for are therefore free evidence about v0. Here
the evidence is agreement: does attempt k's answer repeat an earlier attempt's answer? Bars are calibrated per
(attempt, agreement stratum) with Learn-then-Test fixed sequences and Clopper-Pearson bounds at delta / (K x strata),
so the delivered wrong-answer rate stays <= eps with probability >= 1 - delta (exchangeable questions).

  CAR          a bar per attempt (stage 74)
  CAR+agree    a bar per attempt and agreement stratum (no extra samples, no extra compute)
  CAR+agree-s  a bar per attempt on an agreement-adjusted score: risk x 0.5 when the answer repeats an earlier
               attempt (factor fixed before looking at results); no strata, so no delta split and no data split

Domains
  math   Kaggle PRM run: Qwen2.5-1.5B-Instruct on MATH-500, checker = Math-Shepherd PRM, wrong = differs from gold;
         agreement = same final answer
  rag    RAGTruth test: 6 generators per source as attempts, checker = LettuceDetect (stage 70), wrong = human
         hallucination label; agreement = content-word Jaccard >= 0.5 with an earlier attempt's answer
Evaluation: 50 random halves of the questions (calibrate on one, measure on the other). Coverage gain of CAR+agree
over CAR with a paired bootstrap 95% CI over the 50 splits.

Output: results/value_conditioned/{summary.json,summary.md}
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from choke import risk  # noqa: E402

K, N_SPLIT, EPS = 3, 50, (0.15, 0.2, 0.3)
AGREE_DISCOUNT = 0.5
STOP = set("the a an of to in and or is are was were be by for on at with as that this it its from which".split())


def words(t: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", str(t).lower()) if w not in STOP}


def agree_math(a: str, earlier: list) -> bool:
    return a not in ("None", "", "nan") and a in earlier


def agree_rag(a: set, earlier: list) -> bool:
    return any(len(a & b) / max(len(a | b), 1) >= 0.5 for b in earlier)


def chains_math() -> tuple:
    d = pd.read_json(ROOT / "results" / "inflation" / "prm_samples.jsonl", lines=True)
    out = []
    for pid, g in d.groupby("problem_id"):
        g = g.sort_values("k")
        for seed in range(5):
            o = np.random.default_rng(seed).permutation(len(g))[:K]
            ans = [str(a) for a in g.answer.to_numpy()[o]]
            out.append((pid, 1 - g.prm_min.to_numpy()[o], (~g.correct.to_numpy()[o]).astype(int),
                        [int(k > 0 and agree_math(ans[k], ans[:k])) for k in range(K)]))
    return out


def chains_rag() -> tuple:
    from src.recovery import ragtruth as rt
    resp, _ = rt.load(ROOT / "data" / "external" / "RAGTruth")
    text = {str(r["id"]): r["response"] for r in resp}
    d = pd.read_csv(ROOT / "results" / "riskcontrol" / "scores.csv")
    out = []
    for sid, g in d.groupby("source_id"):
        if len(g) < K:
            continue
        for seed in range(5):
            o = np.random.default_rng(seed).permutation(len(g))[:K]
            ws = [words(text.get(str(i), "")) for i in g.response_id.to_numpy()[o]]
            out.append((sid, g.score.to_numpy()[o], g.halluc.to_numpy()[o],
                        [int(k > 0 and agree_rag(ws[k], ws[:k])) for k in range(K)]))
    return out


def arrays(rows: list) -> tuple:
    q = [r[0] for r in rows]
    _, inv, cnt = np.unique(q, return_inverse=True, return_counts=True)
    return (np.array([r[1] for r in rows], float), np.array([r[2] for r in rows], int),
            np.array([r[3] for r in rows], int), np.stack([1.0 / cnt[inv], inv]))


def calibrate(S, H, G, w, eps, use_agree) -> list:
    taus, reach = [], np.ones(len(S), bool)
    for k in range(K):
        g = G[:, k] if use_agree else np.zeros(len(S), int)
        strata = np.unique(g)
        tk = {v: risk.fixed_sequence([risk.bound(w, H[:, k] == 1, reach & (g == v) & (S[:, k] < t),
                                                 risk.DELTA / (K * len(strata))) for t in risk.TAUS], eps)
              for v in strata}
        taus.append(tk)
        reach &= ~(S[:, k] < np.array([tk.get(v, 0.0) for v in g]))
    return taus


def evaluate(S, H, G, w, taus, use_agree) -> tuple:
    acc, wrong, reach = (np.zeros(len(S), bool) for _ in range(3))
    reach[:] = True
    for k in range(K):
        g = G[:, k] if use_agree else np.zeros(len(S), int)
        ok = reach & (S[:, k] < np.array([taus[k].get(v, 0.0) for v in g]))
        acc |= ok
        wrong |= ok & (H[:, k] == 1)
        reach &= ~ok
    wt = w[0]
    n = (wt * acc).sum()
    return ((wt * wrong).sum() / n if n else 0.0), float(n / wt.sum())


def run(rows: list, rng) -> dict:
    qs = sorted({r[0] for r in rows}, key=str)
    res = {}
    for eps in EPS:
        per = {"CAR": [], "CAR+agree": [], "CAR+agree-s": []}
        for _ in range(N_SPLIT):
            half = {qs[i] for i in rng.permutation(len(qs))[: len(qs) // 2]}
            cal_rows = [r for r in rows if r[0] in half]
            test_rows = [r for r in rows if r[0] not in half]
            Sc, Hc, Gc, wc = arrays(cal_rows)
            St, Ht, Gt, wt = arrays(test_rows)
            for name, ua in (("CAR", False), ("CAR+agree", True)):
                per[name].append(evaluate(St, Ht, Gt, wt, calibrate(Sc, Hc, Gc, wc, eps, ua), ua))
            Sc2, St2 = Sc * (1 - AGREE_DISCOUNT * Gc), St * (1 - AGREE_DISCOUNT * Gt)
            per["CAR+agree-s"].append(evaluate(St2, Ht, Gt, wt, calibrate(Sc2, Hc, Gc, wc, eps, False), False))
        res[str(eps)] = {name: {"violation_rate": float(np.mean([p > eps for p, _ in v])),
                                "wrong_delivered": float(np.mean([p for p, _ in v])),
                                "coverage": float(np.mean([c for _, c in v]))} for name, v in per.items()}
        for name in ("CAR+agree", "CAR+agree-s"):
            gain = np.array([b[1] - a[1] for a, b in zip(per["CAR"], per[name])])
            boot = [gain[rng.integers(0, len(gain), len(gain))].mean() for _ in range(2000)]
            res[str(eps)][f"gain_{name}"] = [float(gain.mean()), *map(float, np.quantile(boot, [0.025, 0.975]))]
    agree_rate = float(np.mean([r[3][k] for r in rows for k in range(1, K)]))
    acc_by = {}
    for v in (0, 1):
        x = [r[2][k] for r in rows for k in range(1, K) if r[3][k] == v]
        acc_by[f"wrong_rate_agree={v}"] = float(np.mean(x)) if x else None
    return {"n_questions": len(qs), "agreement_rate_on_retries": agree_rate, **acc_by, "by_eps": res}


def main() -> None:
    rng = np.random.default_rng(77)
    out = ROOT / "results" / "value_conditioned"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"math": run(chains_math(), rng), "rag": run(chains_rag(), rng)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = ["# Value-conditioned acceptance (exploratory)", "",
          "Coverage = share of questions answered; violation rate = share of 50 splits where wrong-among-delivered > eps "
          f"(a valid method stays <= delta = {risk.DELTA}). Gain = CAR+agree minus CAR coverage, paired bootstrap 95% CI.", ""]
    for dom, s in summary.items():
        md += [f"## {dom} ({s['n_questions']} questions)", "",
               f"retry answers that repeat an earlier attempt: {s['agreement_rate_on_retries']:.2f}; "
               f"wrong rate when repeating {s['wrong_rate_agree=1']:.3f} vs not {s['wrong_rate_agree=0']:.3f}", "",
               "| eps | method | violation rate | coverage | coverage gain vs CAR [95% CI] |", "|---|---|---|---|---|"]
        for eps, x in s["by_eps"].items():
            for name in ("CAR", "CAR+agree", "CAR+agree-s"):
                g = x.get(f"gain_{name}")
                gs = f"{g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]" if g else ""
                md.append(f"| {eps} | {name} | {x[name]['violation_rate']:.2f} | {x[name]['coverage']:.3f} | {gs} |")
        md.append("")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
