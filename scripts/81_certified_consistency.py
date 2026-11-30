"""Stage 81 (CPU, a few minutes per run): certified consistency against voting baselines, with an exact-population
validity check (amendment 3 of results/live_hotpot/PREREGISTRATION.md).

Answers are grouped by equivalence before anything is counted: math by `math-verify` (plus light string
normalisation), HotpotQA by SQuAD normalisation. The delivered answer is wrong if no sample in its group is correct.

Population: every question of the run x NC random orders of its 8 samples. After the first k samples of an order:
  vote@k    plurality answer, ties broken at random (no checker); score 1 - vote share
  wvote@k   checker-weighted vote: each sample weighs 1 - risk; deliver the heaviest answer; score 1 - its weight share
  check@k   plurality answer (ties: lower risk); score = lowest checker risk among its samples
  combo@k   same answer as check; score = cross-fitted logistic P(wrong | share, risk, distinct share)
  combo2@k  ablation of combo without the distinct share
  adaptive  combo at k = 2..K, stop at the first k whose bar is cleared; bars on disjoint folds (one per k), each at
            delta / (K - 1), so every bar is a plain Learn-then-Test on i.i.d. questions
All thresholds: Learn-then-Test, fixed sequence over risk.TAUS, exact Clopper-Pearson, one sample order per
calibration question (combo's logistic is fitted on the other half of the calibration questions, 5 orders each).

Validity: N_REP calibration sets of half the questions, drawn i.i.d. with replacement from the population; the exact
population risk and coverage at the chosen thresholds; reported P(risk > eps). Gains: N_REP two-level bootstrap
replicates (resample the population, then calibrate on a draw from it), mean and 2.5-97.5 percentiles.
Cost: k generator calls, plus k checker calls priced at --checker-ratio generator calls for checker rules.

Output: results/certified_consistency/<run>/{summary.json,summary.md}
"""
from __future__ import annotations

import argparse
import json
import re
import string
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from choke import risk  # noqa: E402

K, KV, NC, N_REP, EPS = 4, 8, 20, 200, (0.1, 0.15, 0.2, 0.3)
INVALID = {"none", "", "nan", "unable to answer"}
RULES = ("vote", "wvote", "check", "combo", "combo2")
FEATS = {"combo": [0, 1, 2], "combo2": [0, 1]}


# ---------------------------------------------------------------- answer equivalence
def squad_norm(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def str_norm(s: str) -> str:
    s = re.sub(r"\\(left|right|!|,|;|displaystyle)", "", s.replace("dfrac", "frac").replace("tfrac", "frac"))
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    return re.sub(r"\s+", "", s).strip("$.")


@lru_cache(maxsize=None)
def _parse(a: str):
    from math_verify import parse
    try:
        return parse("$" + a + "$") or parse(a)
    except Exception:  # noqa: BLE001  (a parser failure falls back to string equality)
        return []


def _same(a: str, b: str) -> bool:
    if str_norm(a) == str_norm(b):
        return True
    from math_verify import verify
    pa, pb = _parse(a), _parse(b)
    try:
        return bool(pa and pb and (verify(pa, pb) or verify(pb, pa)))
    except Exception:  # noqa: BLE001
        return False


def classes(answers: list, domain: str) -> np.ndarray:
    """Group id per sample (-1 = no answer), greedy against the first member of each group."""
    reps, out = [], []
    for a in answers:
        if a is None or str(a).strip().lower() in INVALID:
            out.append(-1)
            continue
        a = str(a)
        if domain == "qa":
            key = squad_norm(a)
            if key not in reps:
                reps.append(key)
            out.append(reps.index(key))
            continue
        for i, r in enumerate(reps):
            if _same(r, a):
                out.append(i)
                break
        else:
            reps.append(a)
            out.append(len(reps) - 1)
    return np.array(out)


# ---------------------------------------------------------------- features
def prefix(cls, s, cor, key, k) -> tuple:
    """Features [share, risk_top, distinct, wshare] and wrong flags [plurality, random-tie vote, weighted vote]."""
    c, w = cls[:k], 1 - s[:k]
    valid = c >= 0
    if not valid.any():
        return [0.0, 1.0, 1.0, 0.0], [1, 1, 1]
    g = np.unique(c[valid])
    cnt = np.array([(c == x).sum() for x in g])
    rmin = np.array([s[:k][c == x].min() for x in g])
    wsum = np.array([w[c == x].sum() for x in g])
    ok = np.array([cor[:k][c == x].any() for x in g])
    top = np.lexsort((rmin, -cnt))[0]
    vt = np.lexsort((key[g], -cnt))[0]
    wt = int(np.argmax(wsum))
    return ([cnt[top] / k, rmin[top], len(g) / k, wsum[wt] / max(w.sum(), 1e-9)],
            [int(not ok[top]), int(not ok[vt]), int(not ok[wt])])


def collision(cls, cor) -> tuple:
    """Unbiased per-question collision of wrong answers, sum_a p(a|wrong)^2, and the old 'repeated' shares."""
    wa = cls[(~cor) & (cls >= 0)]
    cq = np.nan
    if len(wa) >= 2:
        n = np.unique(wa, return_counts=True)[1]
        cq = float((n * (n - 1)).sum() / (len(wa) * (len(wa) - 1)))
    rep = [((cls == cls[j]).sum() > 1, cor[j]) for j in range(len(cls)) if cls[j] >= 0]
    return cq, rep


def load(path: Path, col: str, domain: str) -> dict:
    d = pd.read_json(path, lines=True)
    F, W, Cq, rep_w, rep_c, mixed = [], [], [], [], [], 0
    for qi, (_, g) in enumerate(d.groupby("problem_id", sort=True)):
        g = g.sort_values("k").head(KV)
        if len(g) < KV:
            continue
        s = 1 - g[col].astype(float).fillna(0.0).to_numpy()
        c = g.correct.to_numpy().astype(bool)
        cl = classes(list(g.answer), domain)
        mixed += sum(len(set(c[cl == x])) > 1 for x in set(cl[cl >= 0]))
        cq, rep = collision(cl, c)
        Cq.append(cq)
        rep_w += [r for r, ok in rep if not ok]
        rep_c += [r for r, ok in rep if ok]
        rng = np.random.default_rng(1000 + qi)
        fq, wq = [], []
        for _ in range(NC):
            o = rng.permutation(KV)
            key = rng.random(KV)
            ff, ww = zip(*(prefix(cl[o], s[o], c[o], key, k) for k in range(1, KV + 1)))
            fq.append(ff)
            wq.append(ww)
        F.append(fq)
        W.append(wq)
    Cq = np.array(Cq)
    return {"F": np.array(F), "W": np.array(W), "acc": float(d.correct.mean()),
            "c_q": float(np.nanmean(Cq)), "c_q_n": int(np.isfinite(Cq).sum()),
            "repeat_wrong": float(np.mean(rep_w)) if rep_w else float("nan"),
            "repeat_correct": float(np.mean(rep_c)) if rep_c else float("nan"), "mixed_groups": int(mixed)}


# ---------------------------------------------------------------- calibration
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


def ltt(score, wrong, eps, delta=risk.DELTA) -> float:
    b = [risk.cp_upper(int(wrong[score < t].sum()), int((score < t).sum()), delta)
         if (score < t).sum() >= risk.MIN_PASS else np.nan for t in risk.TAUS]
    return risk.fixed_sequence(b, eps)


def score(rule, f, models, k):
    if rule == "vote":
        return 1 - f[..., 0]
    if rule == "wvote":
        return 1 - f[..., 3]
    if rule == "check":
        return f[..., 1]
    sh = f.shape[:-1]
    return post(models[(rule, k)], f[..., FEATS[rule]].reshape(-1, len(FEATS[rule]))).reshape(sh)


def wrong_of(rule, w):
    return w[..., {"vote": 1, "wvote": 2}.get(rule, 0)]


def replicate(D, pop, eps, rng) -> dict:
    """Calibrate on an i.i.d. draw of len(pop) // 2 questions from pop; exact risk/coverage on pop."""
    F, W = D["F"], D["W"]
    n = len(pop) // 2
    idx = pop[rng.integers(0, len(pop), n)]
    ch = rng.integers(0, NC, (n, 5))
    A = np.zeros(n, bool)
    A[rng.permutation(n)[: n // 2]] = True
    Fp, Wp = F[pop], W[pop]                      # (P, NC, KV, .)
    out, models = {}, {}
    for k in range(2, KV + 1):
        i = k - 1
        f0, w0 = F[idx, ch[:, 0], i], W[idx, ch[:, 0], i]
        for rule in RULES:
            if rule != "vote" and k > K:
                continue
            if rule in FEATS:
                ff = F[idx[A][:, None], ch[A], i].reshape(-1, F.shape[-1])[:, FEATS[rule]]
                ww = W[idx[A][:, None], ch[A], i, 0].reshape(-1)
                models[(rule, k)] = fit_logistic(ff, ww)
                sel = ~A
            else:
                sel = np.ones(n, bool)
            tau = ltt(score(rule, f0[sel], models, k), wrong_of(rule, w0[sel]), eps)
            acc = score(rule, Fp[:, :, i], models, k) < tau
            wr = wrong_of(rule, Wp[:, :, i]) == 1
            out[f"{rule}@{k}"] = ((acc & wr).sum() / acc.sum() if acc.sum() else 0.0, acc.mean(), float(k))
    # adaptive: fold j of the bar half calibrates k = j + 2 on its questions not accepted earlier
    B = np.flatnonzero(~A)
    folds = np.array_split(rng.permutation(B), K - 1)
    ks = range(2, K + 1)
    taus = []
    for j, k in enumerate(ks):
        fi = folds[j]
        f_ = F[idx[fi], ch[fi, 0]]
        reach = np.ones(len(fi), bool)
        for jj, kk in enumerate(list(ks)[:j]):
            reach &= ~(score("combo", f_[:, kk - 1], models, kk) < taus[jj])
        sc = score("combo", f_[reach, k - 1], models, k)
        taus.append(ltt(sc, W[idx[fi], ch[fi, 0], k - 1, 0][reach], eps, risk.DELTA / (K - 1)))
    acc, wrong, calls, reach = (np.zeros(Fp.shape[:2], bool), np.zeros(Fp.shape[:2], bool),
                                np.full(Fp.shape[:2], float(K)), np.ones(Fp.shape[:2], bool))
    for j, k in enumerate(ks):
        ok = reach & (score("combo", Fp[:, :, k - 1], models, k) < taus[j])
        acc |= ok
        wrong = np.where(ok, Wp[:, :, k - 1, 0] == 1, wrong)
        calls = np.where(ok, k, calls)
        reach &= ~ok
    out["adaptive"] = ((acc & wrong).sum() / acc.sum() if acc.sum() else 0.0, acc.mean(), float(calls.mean()))
    return out


def cost(rule_k, calls, ratio) -> float:
    return calls * (1 + (0 if rule_k.startswith("vote") else ratio))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--checker", default="prm_min", help="column holding the checker's P(correct)")
    ap.add_argument("--domain", default="math", choices=("math", "qa"))
    ap.add_argument("--checker-ratio", type=float, default=4.7, help="checker call cost in generator calls")
    ap.add_argument("--reps", type=int, default=N_REP)
    args = ap.parse_args()
    D = load(Path(args.samples), args.checker, args.domain)
    Q = len(D["F"])
    rng = np.random.default_rng(81)
    allq = np.arange(Q)
    res = {"n_questions": Q, "accuracy": D["acc"], "c_q": D["c_q"], "c_q_n": D["c_q_n"],
           "repeat_wrong": D["repeat_wrong"], "repeat_correct": D["repeat_correct"],
           "mixed_groups": D["mixed_groups"], "checker_ratio": args.checker_ratio, "eps": {}}
    for eps in EPS:
        one = [replicate(D, allq, eps, rng) for _ in range(args.reps)]
        two = [replicate(D, rng.integers(0, Q, Q), eps, rng) for _ in range(args.reps)]
        cell = {}
        for r in one[0]:
            v, b = np.array([o[r] for o in one]), np.array([o[r] for o in two])
            cell[r] = {"p_violation": float(np.mean(v[:, 0] > eps)), "risk": float(v[:, 0].mean()),
                       "coverage": float(v[:, 1].mean()), "coverage_boot": [float(np.quantile(b[:, 1], q)) for q in (.025, .975)],
                       "calls": float(v[:, 2].mean()), "cost": cost(r, float(v[:, 2].mean()), args.checker_ratio)}
        gains = {}
        for k in range(2, K + 1):
            for a, b_ in (("combo", "wvote"), ("wvote", "vote"), ("combo", "vote"), ("combo", "combo2"), ("check", "vote")):
                d = np.array([o[f"{a}@{k}"][1] - o[f"{b_}@{k}"][1] for o in two])
                gains[f"{a}@{k}-{b_}@{k}"] = [float(d.mean()), float(np.quantile(d, .025)), float(np.quantile(d, .975))]
            # vote at equal total cost: the largest k' <= KV with k' <= cost of a checker rule at k
            kv = min(KV, int(np.floor(k * (1 + args.checker_ratio) + 1e-9)))
            for a in ("combo", "wvote"):
                d = np.array([o[f"{a}@{k}"][1] - o[f"vote@{kv}"][1] for o in two])
                gains[f"{a}@{k}-vote@{kv}(cost)"] = [float(d.mean()), float(np.quantile(d, .025)), float(np.quantile(d, .975))]
        res["eps"][str(eps)] = {"rules": cell, "gains": gains}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = [f"questions {Q}, accuracy {D['acc']:.3f}, mean c(q) {D['c_q']:.3f} (n={D['c_q_n']}), "
          f"repeated wrong {D['repeat_wrong']:.3f}, repeated correct {D['repeat_correct']:.3f}, "
          f"groups mixing correct and wrong {D['mixed_groups']}, checker ratio {args.checker_ratio}", "",
          "| eps | rule | P(risk > eps) | mean risk | coverage | 95% boot | calls | cost |", "|---|---|---|---|---|---|---|---|"]
    for eps, x in res["eps"].items():
        for r, v in x["rules"].items():
            md.append(f"| {eps} | {r} | {v['p_violation']:.3f} | {v['risk']:.3f} | {v['coverage']:.3f} | "
                      f"[{v['coverage_boot'][0]:.3f}, {v['coverage_boot'][1]:.3f}] | {v['calls']:.2f} | {v['cost']:.1f} |")
    md += ["", "| eps | comparison | coverage gain | 95% two-level bootstrap |", "|---|---|---|---|"]
    for eps, x in res["eps"].items():
        for g, (m, lo, hi) in x["gains"].items():
            md.append(f"| {eps} | {g} | {m:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
