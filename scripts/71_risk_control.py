"""Stage 71 (CPU, seconds): a hallucination budget a user can set, and whether it holds on a new generator.

Proposition 3 says a detect-restart loop delivers hallucinated answers at rate
pi(tau) = P(hallucinated | detector score < tau), whatever the retry budget. So choosing the
detector threshold tau is the whole of risk control: pick tau so that pi(tau) <= eps and the loop
inherits that rate for any budget; the budget only buys coverage.

Methods for choosing tau (fixed-sequence test from strict to lenient thresholds, delta = 0.1):

  naive     largest tau whose empirical P(h | pass) on labelled calibration data is <= eps (no bound)
  cp        same, but with a Clopper-Pearson upper bound (Learn-then-Test; valid in-distribution)
  law       (new) label-shift-adapted: alpha(tau), beta(tau) from labelled source generators; the
            target generator's hallucination rate h_t from its UNLABELLED flag rate (black-box shift
            estimation); pi_t(tau) from Proposition 3; bootstrap upper bound. Needs no labels from
            the target generator.
  oracle    cp on half of the target generator's own labels (reference; not available in practice)

Evaluation: leave one generator out (calibrate on five RAGTruth generators, test on the sixth),
and an in-distribution check (random halves of all responses, 200 splits).

Input:  results/riskcontrol/scores.csv (stage 70)
Output: results/riskcontrol/{logo.csv,in_distribution.csv,summary.json,risk_control.md},
        results/figures/fig30_risk_control.png, app/calibration.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RC = ROOT / "results" / "riskcontrol"
TAUS = np.round(np.linspace(0.02, 0.98, 49), 2)
EPS = [0.10, 0.15, 0.20, 0.30]
DELTA = 0.1
MIN_PASS = 20          # thresholds passing fewer responses are skipped, not tested (uses scores only)
N_BOOT = 300


def cp_upper(k: int, n: int, delta: float = DELTA) -> float:
    """One-sided (1 - delta) Clopper-Pearson upper bound for a binomial proportion."""
    return 1.0 if k >= n else float(beta_dist.ppf(1 - delta, k + 1, n - k))


def fixed_sequence(bounds: np.ndarray, eps: float) -> float:
    """Largest tau reached before the first bound exceeds eps (strict -> lenient). 0 = always abstain."""
    chosen = 0.0
    for tau, b in zip(TAUS, bounds):
        if np.isnan(b):
            continue
        if b > eps:
            break
        chosen = tau
    return chosen


def pass_stats(s: np.ndarray, h: np.ndarray) -> tuple:
    p = s[None, :] < TAUS[:, None]                 # thresholds x responses
    n = p.sum(1)
    k = (p & (h[None, :] == 1)).sum(1)
    return n, k


def choose_naive(s, h, eps):
    n, k = pass_stats(s, h)
    return fixed_sequence(np.where(n >= MIN_PASS, k / np.maximum(n, 1), np.nan), eps)


def choose_cp(s, h, eps):
    n, k = pass_stats(s, h)
    return fixed_sequence(np.array([cp_upper(ki, ni) if ni >= MIN_PASS else np.nan for ni, ki in zip(n, k)]), eps)


def law_curve(s_src, h_src, s_tgt) -> np.ndarray:
    """pi_t(tau) from Proposition 3 with source error rates and the target's estimated h."""
    flag = s_src[None, :] >= TAUS[:, None]
    alpha = flag[:, h_src == 0].mean(1)            # false alarm
    beta_ = 1 - flag[:, h_src == 1].mean(1)        # miss
    q_t = (s_tgt[None, :] >= TAUS[:, None]).mean(1)
    j = int(np.argmax(1 - alpha - beta_))          # most informative threshold for shift estimation
    h_t = float(np.clip((q_t[j] - alpha[j]) / max(1 - alpha[j] - beta_[j], 1e-6), 0, 1))
    num = h_t * beta_
    return num / np.maximum(num + (1 - h_t) * (1 - alpha), 1e-12), h_t


def choose_law(s_src, h_src, s_tgt, eps, rng, return_h=False):
    point, h_t = law_curve(s_src, h_src, s_tgt)
    boots = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(s_src), len(s_src))
        t = rng.integers(0, len(s_tgt), len(s_tgt))
        boots.append(law_curve(s_src[i], h_src[i], s_tgt[t])[0])
    upper = np.quantile(np.array(boots), 1 - DELTA, axis=0)
    upper[(s_tgt[None, :] < TAUS[:, None]).sum(1) < MIN_PASS] = np.nan
    tau = fixed_sequence(upper, eps)
    return (tau, h_t) if return_h else tau


def realised(s, h, tau) -> dict:
    p = s < tau
    return {"tau": tau, "pass_rate": float(p.mean()), "pi": float(h[p].mean()) if p.any() else 0.0,
            "n_pass": int(p.sum()), "answered_k4": float(1 - (1 - p.mean()) ** 4)}


def main() -> None:
    rng = np.random.default_rng(71)
    df = pd.read_csv(RC / "scores.csv")
    models = sorted(df.model.unique())
    rows = []
    for t in models:
        src, tgt = df[df.model != t], df[df.model == t]
        ss, hs, st, ht = src.score.to_numpy(), src.halluc.to_numpy(), tgt.score.to_numpy(), tgt.halluc.to_numpy()
        half = rng.permutation(len(tgt)) < len(tgt) // 2
        for eps in EPS:
            taus = {"naive": choose_naive(ss, hs, eps), "cp": choose_cp(ss, hs, eps)}
            taus["law"], h_est = choose_law(ss, hs, st, eps, rng, return_h=True)
            taus["oracle"] = choose_cp(st[half], ht[half], eps)
            for m, tau in taus.items():
                ev = realised(st[~half], ht[~half], tau) if m == "oracle" else realised(st, ht, tau)
                rows.append({"target": t, "h_true": ht.mean(), "h_est": h_est, "eps": eps, "method": m, **ev,
                             "violation": int(ev["pi"] > eps)})
    logo = pd.DataFrame(rows)
    logo.to_csv(RC / "logo.csv", index=False)

    ind = []
    s_all, h_all = df.score.to_numpy(), df.halluc.to_numpy()
    for _ in range(200):
        m = rng.permutation(len(df)) < len(df) // 2
        for eps in EPS:
            for name, f in (("naive", choose_naive), ("cp", choose_cp)):
                ev = realised(s_all[~m], h_all[~m], f(s_all[m], h_all[m], eps))
                ind.append({"eps": eps, "method": name, **ev, "violation": int(ev["pi"] > eps)})
    ind = pd.DataFrame(ind)
    ind.to_csv(RC / "in_distribution.csv", index=False)

    agg = logo.groupby(["method", "eps"]).agg(violations=("violation", "sum"), mean_pi=("pi", "mean"),
                                              worst_pi=("pi", "max"), mean_pass=("pass_rate", "mean"),
                                              mean_answered_k4=("answered_k4", "mean")).reset_index()
    agg_ind = ind.groupby(["method", "eps"]).agg(violation_rate=("violation", "mean"), mean_pi=("pi", "mean"),
                                                 mean_pass=("pass_rate", "mean")).reset_index()
    per_model = df.groupby("model").agg(n=("halluc", "size"), h=("halluc", "mean")).reset_index()
    summary = {"n_responses": int(len(df)), "delta": DELTA, "per_model": per_model.to_dict("records"),
               "logo": agg.to_dict("records"), "in_distribution": agg_ind.to_dict("records")}
    (RC / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = ["# Risk-controlled restart: a hallucination budget that survives a new generator (exploratory)", "",
          f"{len(df)} human-labelled RAGTruth test responses, six generators, detector D = LettuceDetect-base, "
          f"delta = {DELTA}. A method *violates* when the target generator's realised P(hallucinated | pass) "
          "exceeds the budget eps.", "", "## Generators", "", per_model.to_markdown(index=False, floatfmt=".3f"),
          "", "## Leave one generator out (6 targets per row)", "",
          agg.to_markdown(index=False, floatfmt=".3f"), "",
          "## In distribution (200 random halves, all generators pooled)", "",
          agg_ind.to_markdown(index=False, floatfmt=".3f"), "",
          "## Per target", "", logo.to_markdown(index=False, floatfmt=".3f")]
    (RC / "risk_control.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    style = {"naive": ("tab:red", "x"), "cp": ("tab:orange", "s"), "law": ("tab:blue", "o"), "oracle": ("grey", "^")}
    for m, (c, mk) in style.items():
        d = logo[logo.method == m]
        jitter = {e: i * 0.004 for i, e in enumerate(style)}[m]
        ax[0].scatter(d.eps + jitter, d.pi, c=c, marker=mk, label=m, alpha=0.8)
        g = d.groupby("eps").pass_rate.mean()
        ax[1].plot(g.index, g.values, marker=mk, c=c, label=m)
    ax[0].plot([0.08, 0.32], [0.08, 0.32], "k--", lw=1, label="budget")
    ax[0].set(xlabel="hallucination budget eps", ylabel="realised P(halluc | pass) on held-out generator",
              title="Does the budget hold on an unseen generator?")
    ax[1].set(xlabel="hallucination budget eps", ylabel="first-attempt pass rate", title="What it costs in coverage")
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "fig30_risk_control.png", dpi=150)

    # thresholds for the demo app: cp on all labelled responses (the app's generator is not in RAGTruth)
    cal = {"detector": "KRLabsOrg/lettucedect-base-modernbert-en-v1", "delta": DELTA, "method": "cp, all six generators",
           "thresholds": {str(e): choose_cp(s_all, h_all, e) for e in EPS}}
    cal["delivered"] = {e: realised(s_all, h_all, t)["pi"] for e, t in cal["thresholds"].items() if t > 0}  # shown in the app
    (ROOT / "app").mkdir(exist_ok=True)
    (ROOT / "app" / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    print(agg.to_string(), "\n", agg_ind.to_string(), "\n", json.dumps(cal))


if __name__ == "__main__":
    main()
