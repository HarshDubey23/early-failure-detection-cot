"""Stage 72 (CPU, seconds): how much does the guarded answer chain cut hallucination? Exact, human-labelled.

RAGTruth gives, for every test source, answers from six LLMs, each labelled by people for hallucination.
That lets us replay a deployed system with no LLM judge: every answer it delivers already has a human
label. Policies (detector D = LettuceDetect-base, threshold tau = 0.5, its default; no tuning on test data):

  none          one model answers, nothing checked (averaged over the six models)
  best model    GPT-4 alone, nothing checked
  block         one model; deliver if D passes, otherwise abstain (what grounding checks in AWS/Azure do)
  chain-K       ours: try models in turn (up to K), deliver the first answer D passes, otherwise abstain;
                averaged over all 720 orders of the six models
  best-of-K     pick the answer D scores lowest among K models, always answer

Reported per policy: hallucination rate of delivered answers, coverage (share of questions answered),
hallucinated answers per 100 questions asked, and model calls per question. 95% intervals: bootstrap
over sources (2,000 resamples).

Input:  results/riskcontrol/scores.csv (stage 70)
Output: results/guarded_chain/{summary.csv,summary.md,per_task.csv}, results/figures/fig31_guarded_chain.png
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "guarded_chain"
TAU = 0.5
N_BOOT = 2000


def load(scores: str = "scores.csv") -> tuple:
    df = pd.read_csv(ROOT / "results" / "riskcontrol" / scores)
    models = sorted(df.model.unique())
    full = df.groupby("source_id").model.nunique() == len(models)      # sources answered by all six
    df = df[df.source_id.isin(full[full].index)]
    S = df.pivot(index="source_id", columns="model", values="score")[models].to_numpy()
    H = df.pivot(index="source_id", columns="model", values="halluc")[models].to_numpy()
    task = df.groupby("source_id").task.first().reindex(df.pivot(index="source_id", columns="model", values="score").index)
    return S, H, models, task.to_numpy()


def policies(S: np.ndarray, H: np.ndarray, models: list, tau: float = TAU) -> dict:
    """Per policy: arrays over sources of (answered, hallucinated, calls), averaged over model orders."""
    P = S < tau
    n, k = S.shape
    out = {"none": (np.ones(n), H.mean(1), np.ones(n)),
           "best model (GPT-4)": (np.ones(n), H[:, models.index("gpt-4-0613")].astype(float), np.ones(n)),
           "block": (P.mean(1), (P & (H == 1)).mean(1), np.ones(n))}
    orders = list(itertools.permutations(range(k)))
    for K in (2, 3, 6):
        ans, hal, calls = np.zeros(n), np.zeros(n), np.zeros(n)
        for o in orders:
            o = list(o[:K])
            p, h = P[:, o], H[:, o]
            first = np.where(p.any(1), p.argmax(1), K)                 # index of first passing answer
            got = first < K
            ans += got
            hal += np.where(got, h[np.arange(n), np.minimum(first, K - 1)], 0)
            calls += np.where(got, first + 1, K)
        m = len(orders)
        out[f"chain-{K} (ours)"] = (ans / m, hal / m, calls / m)
    for K in (3, 6):
        ans, hal = np.zeros(n), np.zeros(n)
        sub = list(itertools.combinations(range(k), K))
        for c in sub:
            c = list(c)
            j = np.argmin(S[:, c], 1)
            hal += H[:, c][np.arange(n), j]
        out[f"best-of-{K}"] = (np.ones(n), hal / len(sub), np.full(n, float(K)))
    return out


def summarise(pol: dict) -> dict:
    res = {}
    for name, (a, h, c) in pol.items():
        res[name] = {"delivered_halluc_%": 100 * h.sum() / max(a.sum(), 1e-12), "coverage_%": 100 * a.mean(),
                     "halluc_per_100_questions": 100 * h.mean(), "calls_per_question": c.mean()}
    return res


def main() -> None:
    global OUT
    scores = sys.argv[1] if len(sys.argv) > 1 else "scores.csv"     # scores_minicheck.csv: same chain, MiniCheck as detector
    if scores != "scores.csv":
        OUT = OUT.with_name(OUT.name + "_" + Path(scores).stem.replace("scores_", ""))
    S, H, models, task = load(scores)
    n = len(S)
    pol = policies(S, H, models)                 # per-source outcomes; the bootstrap only resamples sources
    point = summarise(pol)
    rng = np.random.default_rng(72)
    boots = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        boots.append(summarise({k: tuple(x[i] for x in v) for k, v in pol.items()}))
    base = point["none"]["halluc_per_100_questions"]
    rows = []
    for name, v in point.items():
        row = {"policy": name}
        for key, val in v.items():
            lo, hi = np.quantile([b[name][key] for b in boots], [0.025, 0.975])
            row[key] = f"{val:.1f} [{lo:.1f}, {hi:.1f}]" if key != "calls_per_question" else f"{val:.2f}"
        rel = [100 * (1 - b[name]["delivered_halluc_%"] / b["none"]["delivered_halluc_%"]) for b in boots]
        row["delivered_halluc_reduction_vs_none_%"] = (
            f"{100 * (1 - v['delivered_halluc_%'] / point['none']['delivered_halluc_%']):.1f} "
            f"[{np.quantile(rel, 0.025):.1f}, {np.quantile(rel, 0.975):.1f}]")
        rows.append(row)
    tab = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT / "summary.csv", index=False)

    # the question a user asks: "I use model m. How much does the guard cut?" (m first, others as fallback)
    P, per_model = S < TAU, []
    for j, m in enumerate(models):
        rest = [x for x in range(len(models)) if x != j]
        row = {"model": m, "none_%": 100 * H[:, j].mean(),
               "block: delivered_%": 100 * H[P[:, j], j].mean(), "block: coverage_%": 100 * P[:, j].mean()}
        for K in (3, 6):
            a = h = c = 0
            perms = list(itertools.permutations(rest, K - 1))
            for o in perms:
                o = [j, *o]
                p, hh = P[:, o], H[:, o]
                first = np.where(p.any(1), p.argmax(1), K)
                got = first < K
                a, h = a + got, h + np.where(got, hh[np.arange(n), np.minimum(first, K - 1)], 0)
                c = c + np.where(got, first + 1, K)
            a, h, c = a / len(perms), h / len(perms), c / len(perms)
            row[f"chain-{K}: delivered_%"] = 100 * h.sum() / a.sum()
            row[f"chain-{K}: coverage_%"] = 100 * a.mean()
            row[f"chain-{K}: calls"] = c.mean()
        row["chain-3 reduction vs none_%"] = 100 * (1 - row["chain-3: delivered_%"] / row["none_%"])
        per_model.append(row)
    per_model = pd.DataFrame(per_model).round(1)
    per_model.to_csv(OUT / "per_model.csv", index=False)

    per_task = []
    for t in sorted(set(task)):
        m = task == t
        s = summarise(policies(S[m], H[m], models))
        for name in ("none", "block", "chain-3 (ours)", "chain-6 (ours)"):
            per_task.append({"task": t, "policy": name, **{k: round(v, 1) for k, v in s[name].items()}})
    pd.DataFrame(per_task).to_csv(OUT / "per_task.csv", index=False)

    sweep = []
    for tau in np.round(np.linspace(0.05, 0.95, 19), 2):
        s = summarise(policies(S, H, models, tau))
        for name in ("block", "chain-3 (ours)", "chain-6 (ours)"):
            sweep.append({"tau": tau, "policy": name, **s[name]})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(OUT / "tau_sweep.csv", index=False)

    md = [f"# Guarded answer chain on RAGTruth: exact, human-labelled ({n} sources x {len(models)} LLMs, tau = {TAU})", "",
          f"Base rate: {base:.1f}% of answers from an unguarded model contain a hallucination (human labels).", "",
          tab.to_markdown(index=False), "", "## By the model you use (it answers first; the others are fallbacks)", "",
          per_model.to_markdown(index=False), "", "## By task", "", pd.DataFrame(per_task).to_markdown(index=False)]
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, c in (("block", "tab:orange"), ("chain-3 (ours)", "tab:blue"), ("chain-6 (ours)", "tab:green")):
        d = sweep[sweep.policy == name]
        ax.plot(d["coverage_%"], d["delivered_halluc_%"], marker="o", ms=3, c=c, label=name)
    ax.scatter([100], [point["none"]["delivered_halluc_%"]], c="tab:red", marker="x", s=60, label="no guard", zorder=5)
    ax.scatter([100], [point["best model (GPT-4)"]["delivered_halluc_%"]], c="k", marker="^", label="GPT-4, no guard", zorder=5)
    ax.set(xlabel="questions answered (%)", ylabel="delivered answers hallucinated (%, human labels)",
           title="Fewer hallucinations at every coverage")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / f"fig31_{OUT.name}.png", dpi=150)
    print("\n".join(md[:6]))


if __name__ == "__main__":
    sys.exit(main())
