"""Stage 80 (CPU, ~1 min): figures and the per-run table of the retry-loop paper (paper2/), recomputed from the
sample files of every pre-registered run and the stage 78 summaries.

  fig1  retry inflation: wrong share among checker passes (risk < 0.5), first attempt vs a retry after a rejection
  fig2  answered share at eps = 0.2: CAR vs value-conditioned posterior, with each run's wrong-answer collision rate
  `python scripts/80_paper2_figures.py cc` (stage 81 summaries only):
  fig2_attempt  single bar, loop-level bar, CAR (disjoint folds) and VC-loop against randomised vote, exact
        population, eps = 0.2, with P(risk > eps) above each bar
  fig3  answered share at eps = 0.2 against total cost (FLOPs in generator calls) for randomised vote, k-normalised
        weighted vote and combo, per math run
Output: paper2/figures/{fig1_inflation.pdf,fig2_coverage.pdf,fig3_cost.pdf}, paper2/runs.json
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
X = ROOT / "data" / "external" / "exp_runs"
RUNS = [  # label, samples file, stage 78 summary, domain
    ("Qwen2.5-1.5B / PRM", ROOT / "results/inflation/prm_samples.jsonl", "tournament", "math"),
    ("Qwen2.5-Math-1.5B / PRM", X / "math_qwenmath15.jsonl", "tournament_runs/math_qwenmath15", "math"),
    ("Phi-3.5-mini / PRM", X / "math_phi35.jsonl", "tournament_runs/math_phi35", "math"),
    ("SmolLM2-1.7B / PRM", X / "math_smollm2.jsonl", "tournament_runs/math_smollm2", "math"),
    ("Qwen2.5-1.5B / LLM judge", X / "math_judge_qwen15.jsonl", "tournament_runs/math_judge_qwen15", "math"),
    ("Qwen2.5-7B / LettuceDetect", X / "hotpot_qwen7b.jsonl", "tournament_runs/hotpot_qwen7b", "HotpotQA"),
    ("Phi-3.5-mini / LettuceDetect", X / "hotpot_phi35.jsonl", "tournament_runs/hotpot_phi35", "HotpotQA"),
]
K = 4


def inflation(d: pd.DataFrame, rng) -> dict:
    first, retry = [], []
    for pid, g in d.groupby("problem_id"):
        g = g.sort_values("k")
        for seed in range(5):
            o = np.random.default_rng(seed).permutation(len(g))[:K]
            ok = g.prm_min.to_numpy()[o] > 0.5
            wrong = ~g.correct.to_numpy()[o].astype(bool)
            if ok.any():
                k = int(np.argmax(ok))
                (first if k == 0 else retry).append((pid, wrong[k]))
    out = {}
    for name, rows in (("first", first), ("retry", retry)):
        q = np.array([p for p, _ in rows])
        w = np.array([x for _, x in rows], float)
        u = np.unique(q)
        idx = {v: np.where(q == v)[0] for v in u}
        b = [w[np.concatenate([idx[v] for v in rng.choice(u, len(u))])].mean() for _ in range(500)]
        out[name] = [float(w.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)), int(len(w))]
    return out


def pi_k(d: pd.DataFrame) -> list:
    """Prop. 1 measured: wrong share among answers accepted at attempt k (fixed bar, risk < 0.5), k = 1..K."""
    acc = [[] for _ in range(K)]
    for pid, g in d.groupby("problem_id"):
        g = g.sort_values("k")
        for seed in range(5):
            o = np.random.default_rng(seed).permutation(len(g))[:K]
            ok = g.prm_min.to_numpy()[o] > 0.5
            if ok.any():
                k = int(np.argmax(ok))
                acc[k].append(not bool(g.correct.to_numpy()[o][k]))
    return [[float(np.mean(a)) if a else None, len(a)] for a in acc]


def collision(d: pd.DataFrame) -> tuple:
    d = d.assign(answer=d.answer.astype(str))
    d = d[~d.answer.isin(["None", "", "nan", "unable to answer"])]
    rep = lambda x: float((x.groupby(["problem_id", "answer"]).answer.transform("size") > 1).mean())  # noqa: E731
    return rep(d[~d.correct.astype(bool)]), rep(d[d.correct.astype(bool)])


def main() -> None:
    rng = np.random.default_rng(80)
    out = ROOT / "paper2" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for label, f, summ, dom in RUNS:
        d = pd.read_json(f, lines=True)
        s = json.loads((ROOT / "results" / summ / "summary.json").read_text())
        c_w, c_c = collision(d)
        runs.append({"label": label, "domain": dom, "n_questions": int(d.problem_id.nunique()),
                     "accuracy": float(d.correct.mean()), "inflation": inflation(d, rng), "collision_wrong": c_w,
                     "repeat_correct": c_c, "pi_k": pi_k(d), "tournament": s})
    (ROOT / "paper2" / "runs.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for i, r in enumerate(runs):
        a, b = r["inflation"]["first"], r["inflation"]["retry"]
        ax.plot([a[0], b[0]], [i, i], color="0.75", lw=2, zorder=1)
        ax.errorbar(a[0], i, xerr=[[a[0] - a[1]], [a[2] - a[0]]], fmt="o", color="#2b4c7e", ms=4, lw=1, zorder=2)
        ax.errorbar(b[0], i, xerr=[[b[0] - b[1]], [b[2] - b[0]]], fmt="o", color="#b8400f", ms=4, lw=1, zorder=2)
    ax.set_yticks(range(len(runs)), [r["label"] for r in runs], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel("wrong among checker passes")
    ax.plot([], [], "o", color="#2b4c7e", label="first attempt")
    ax.plot([], [], "o", color="#b8400f", label="retry after a rejection")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig1_inflation.pdf")

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    y = np.arange(len(runs))
    car = [r["tournament"]["0.2"]["CAR"]["coverage"] for r in runs]
    post = [r["tournament"]["0.2"]["posterior"]["coverage"] for r in runs]
    ax.barh(y - 0.2, car, 0.38, color="0.7", label="CAR")
    ax.barh(y + 0.2, post, 0.38, color="#1d6b47", label="value-conditioned")
    for i, r in enumerate(runs):
        ax.text(max(car[i], post[i]) + 0.01, i, f"c={r['collision_wrong']:.2f}", va="center", fontsize=6)
    ax.set_yticks(y, [r["label"] for r in runs], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.7)
    ax.set_xlabel(r"answered at $\varepsilon=0.2$")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig2_coverage.pdf")
    for r in runs:
        print(r["label"], "pi_k:", " ".join(f"{x:.3f}(n={n})" if x is not None else "-" for x, n in r["pi_k"]))
    for r in runs:
        i = r["inflation"]
        print(f"{r['label']:<30} acc {r['accuracy']:.3f} c {r['collision_wrong']:.2f}/{r['repeat_correct']:.2f} "
              f"first {i['first'][0]:.3f} retry {i['retry'][0]:.3f}")


CC_RUNS = [("Qwen2.5-1.5B / PRM", "math_qwen15_prm"), ("Qwen2.5-1.5B / judge", "math_judge_qwen15"),
           ("Phi-3.5-mini / PRM", "math_phi35")]


def fig3() -> None:
    fig, axs = plt.subplots(1, len(CC_RUNS), figsize=(7.0, 2.2), sharey=True)
    for ax, (label, d) in zip(axs, CC_RUNS):
        r = json.loads((ROOT / "results/certified_consistency" / d / "summary.json").read_text())["eps"]["0.2"]["rules"]
        for rule, col, mk in (("vote_rt", "0.35", "o"), ("wvotek", "#2b4c7e", "s"), ("combo", "#b8400f", "^")):
            ks = [k for k in range(2, 9) if f"{rule}@{k}" in r]
            ax.plot([r[f"{rule}@{k}"]["cost"] for k in ks], [r[f"{rule}@{k}"]["coverage"] for k in ks],
                    marker=mk, color=col, ms=3.5, lw=1, label={"vote_rt": "vote (rand.)", "wvotek": "weighted vote"}.get(rule, rule))
        ax.set_title(label, fontsize=7)
        ax.set_xlabel("cost (generator-call FLOPs)", fontsize=7)
        ax.tick_params(labelsize=6.5)
    axs[0].set_ylabel(r"answered at $\varepsilon=0.2$", fontsize=7)
    axs[0].legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "paper2/figures/fig3_cost.pdf")


def fig2() -> None:
    """Attempt-indexed rules, exact population, eps = 0.2: answered share (bars) and P(risk > eps) (labels)."""
    rules = (("single", "single bar (invalid)", "#b8400f"), ("loop", "loop bar", "#2b4c7e"), ("car", "CAR (folds)", "0.6"),
             ("vc_loop", "VC-loop", "#3b7d3b"), ("vote_rt@3", "vote@3 (rand.)", "0.25"))
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    w = 0.16
    for i, (label, d) in enumerate(CC_RUNS):
        r = json.loads((ROOT / "results/certified_consistency" / d / "summary.json").read_text())["eps"]["0.2"]["rules"]
        for j, (rule, name, col) in enumerate(rules):
            x = i + (j - 2) * w
            ax.bar(x, r[rule]["coverage"], w, color=col, label=name if i == 0 else None)
            ax.text(x, r[rule]["coverage"] + 0.01, f"{r[rule]['p_violation']:.2f}", ha="center", fontsize=4.5, rotation=90)
    ax.set_xticks(range(len(CC_RUNS)))
    ax.set_xticklabels([line.replace(" / ", "\n") for line, _ in CC_RUNS], fontsize=6)
    ax.set_ylabel(r"answered at $\varepsilon=0.2$", fontsize=7)
    ax.tick_params(labelsize=6.5)
    ax.set_ylim(0, 0.9)
    ax.legend(fontsize=5.5, frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(ROOT / "paper2/figures/fig2_attempt.pdf")


LB_RUNS = [("Qwen2.5-1.5B MATH / PRM", "math_qwen15_prm", 4.95), ("R1 Qwen2.5-7B MATH / PRM", "r1_math_qwen7b_prm", 1.0),
           ("R1 Qwen2.5-7B MATH / judge", "r1_math_qwen7b_judge", 1.01), ("R2 Qwen2.5-1.5B GSM8K / PRM", "r2_gsm8k_qwen15_prm", 4.95),
           ("R2 Qwen2.5-1.5B GSM8K / judge", "r2_gsm8k_qwen15_judge", 5.06)]


def fig4() -> None:
    """Stage 85, eps = 0.2: checker-free adaptive-consistency loop (Kmax = 2..8) vs loop and VC-loop, against FLOPs."""
    fig, axs = plt.subplots(1, len(LB_RUNS), figsize=(7.0, 1.9), sharey=True)
    for ax, (label, d, rho) in zip(axs, LB_RUNS):
        r = json.loads((ROOT / "results/loop_baselines" / d / "summary.json").read_text())["eps"]["0.2"]["rules"]
        ks = [k for k in range(2, 9) if f"ac@{k}" in r]
        ax.plot([r[f"ac@{k}"]["calls"] for k in ks], [r[f"ac@{k}"]["coverage"] for k in ks], marker="o", ms=3, lw=1,
                color="0.35", label="AC loop (no checker)")
        for rule, col, mk, name in (("loop", "#2b4c7e", "s", "loop bar"), ("vc_loop", "#3b7d3b", "^", "VC-loop")):
            ax.plot([r[rule]["calls"] * (1 + rho)], [r[rule]["coverage"]], marker=mk, color=col, ms=5, ls="", label=name)
        ax.set_title(label, fontsize=6)
        ax.set_xlabel("FLOPs (generator calls)", fontsize=6.5)
        ax.tick_params(labelsize=6)
    axs[0].set_ylabel(r"answered at $\varepsilon=0.2$", fontsize=7)
    axs[0].legend(fontsize=5.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "paper2/figures/fig4_ac_loop.pdf")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["cc"]:
        fig2()
        fig3()
    elif sys.argv[1:] == ["ac"]:
        fig4()
    else:
        main()
