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
        for rule, col, mk in (("vote", "0.35", "o"), ("wvotek", "#2b4c7e", "s"), ("combo", "#b8400f", "^")):
            ks = [k for k in range(2, 9) if f"{rule}@{k}" in r]
            ax.plot([r[f"{rule}@{k}"]["cost"] for k in ks], [r[f"{rule}@{k}"]["coverage"] for k in ks],
                    marker=mk, color=col, ms=3.5, lw=1, label={"vote": "vote", "wvotek": "weighted vote"}.get(rule, rule))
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
             ("vc_loop", "VC-loop", "#3b7d3b"), ("vote@3", "vote@3", "0.25"))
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
    """Stage 85 (amendment 8), eps = 0.2: Pareto frontiers. Checker-free share loop (deterministic score, Kmax = 2..8),
    loop bar and VC-loop over attempt budgets K' = 2, 3, 4, 6, 8; answered share against mean generator calls (top)
    and against FLOPs in generator calls (bottom; checker calls priced at the stage-82 ratio)."""
    fig, axs = plt.subplots(2, len(LB_RUNS), figsize=(7.0, 3.4), sharey=True)
    for j, (label, d, rho) in enumerate(LB_RUNS):
        r = json.loads((ROOT / "results/loop_baselines" / d / "summary.json").read_text())["eps"]["0.2"]["rules"]
        r["loop@4"], r["vc_loop@4"] = r["loop"], r["vc_loop"]
        for i, flops in enumerate((False, True)):
            ax = axs[i, j]
            ks = [k for k in range(2, 9) if f"ac@{k}" in r]
            ax.plot([r[f"ac@{k}"]["calls"] for k in ks], [r[f"ac@{k}"]["coverage"] for k in ks], marker="o", ms=2.5,
                    lw=1, color="0.35", label="share loop (no checker)")
            for rule, col, mk, name in (("loop", "#2b4c7e", "s", "loop bar"), ("vc_loop", "#3b7d3b", "^", "VC-loop")):
                kk = [k for k in (2, 3, 4, 6, 8) if f"{rule}@{k}" in r]
                ax.plot([r[f"{rule}@{k}"]["calls"] * (1 + rho * flops) for k in kk], [r[f"{rule}@{k}"]["coverage"] for k in kk],
                        marker=mk, color=col, ms=3, lw=1, label=name)
            ax.tick_params(labelsize=6)
            if i == 0:
                ax.set_title(label.replace(" MATH", "\nMATH").replace(" GSM8K", "\nGSM8K"), fontsize=6)
            ax.set_xlabel("FLOPs (generator calls)" if flops else "generator calls", fontsize=6.5)
        axs[0, j].set_xlim(left=0)
        axs[1, j].set_xlim(left=0)
    for i in range(2):
        axs[i, 0].set_ylabel(r"answered at $\varepsilon=0.2$", fontsize=7)
    axs[1, 0].legend(fontsize=5.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(ROOT / "paper2/figures/fig4_ac_loop.pdf")


TAB_RUNS = [("Qwen2.5-1.5B / PRM", "math_qwen15_prm"), ("Qwen2.5-1.5B / judge", "math_judge_qwen15"),
            ("Phi-3.5-mini / PRM", "math_phi35"), ("R1 Qwen2.5-7B MATH / PRM", "r1_math_qwen7b_prm"),
            ("R1 Qwen2.5-7B MATH / judge", "r1_math_qwen7b_judge"), ("R2 Qwen2.5-1.5B GSM8K / PRM", "r2_gsm8k_qwen15_prm"),
            ("R2 Qwen2.5-1.5B GSM8K / judge", "r2_gsm8k_qwen15_judge"),
            ("R3 Qwen2.5-Math-1.5B GSM8K / PRM", "r3_gsm8k_qwenmath15_prm"),
            ("R3 Qwen2.5-Math-1.5B GSM8K / judge", "r3_gsm8k_qwenmath15_judge"),
            ("R4 deepseek-math-7b MATH / PRM$^\\dagger$", "r4_math_dsmath7b_prm")]


def tables() -> None:
    """Stage 85 rows for paper2/main.tex (Tables exceed and ac), written between the %ACROWS / %EXROWS markers."""
    import re
    f = lambda g: f"${g['expected_gain']:+.3f}$ [${g['ci95'][0]:+.2f}$, ${g['ci95'][1]:+.2f}$]"  # noqa: E731
    b = lambda g: ("\\textbf{" + f(g) + "}") if g["ci95"][0] > 0 or g["ci95"][1] < 0 else f(g)  # noqa: E731
    rs = lambda x: "$\\infty$" if x == float("inf") else f"{x:+.2f}"  # noqa: E731
    ac, ex = [], []
    for lab, d in TAB_RUNS:
        s = json.loads((ROOT / "results/loop_baselines" / d / "summary.json").read_text())
        e = s["eps"]["0.2"]
        R, G, M = e["rules"], e["gains"], e["matched"]
        v, mc, mf = R["vc_loop"], M["calls"], M["flops"]
        ac.append(f"{lab} & {s['accuracy']:.2f} & {v['coverage']:.3f} ({v['calls']:.2f}; {v['calls'] * (1 + s['rho']):.1f}) & "
                  f"{R['ac@4']['coverage']:.3f} ({R['ac@4']['calls']:.2f}) & {mc[3:]}: {R[mc]['coverage']:.3f} & "
                  f"{mf[3:]}: {R[mf]['coverage']:.3f} ({R[mf]['calls']:.2f}) & {b(G['vc_loop-ac(calls)'])} & "
                  f"{b(G['vc_loop-ac(flops)'])} & {rs(e['break_even_rho']['vc_loop'])} ({s['rho']:.2f})\\\\")
        row = [lab]
        for k in ("single", "loop", "vc_loop"):
            x = R[k]
            row.append(f"{x['p_violation']:.2f} / {x['p_violation_02']:.2f} / {x['risk_mean']:.3f} / {x['risk_p90']:.3f} / "
                       f"{x['risk_max']:.3f}")
        acs = [k for k in R if k.startswith("ac@")]
        row.append(f"{max(R[k]['p_violation'] for k in acs):.2f} / {max(R[k]['p_violation_02'] for k in acs):.2f} / "
                   f"{min(R[k]['risk_mean'] for k in acs):.3f}--{max(R[k]['risk_mean'] for k in acs):.3f}")
        ex.append(" & ".join(row) + "\\\\")
    tex = ROOT / "paper2/main.tex"
    t = tex.read_text(encoding="utf-8")
    for tag, rows in (("ACROWS", ac), ("EXROWS", ex)):
        rows = rows[:3] + ["\\midrule"] + rows[3:]
        t = re.sub(rf"%{tag}-BEGIN\n.*?%{tag}-END", lambda m: f"%{tag}-BEGIN\n" + "\n".join(rows) + f"\n%{tag}-END",
                   t, flags=re.S)
    tex.write_text(t, encoding="utf-8")


HY_RUNS = [("Qwen2.5-1.5B MATH / PRM", "math_qwen15_prm"), ("Qwen2.5-1.5B MATH / judge", "math_judge_qwen15"),
           ("Phi-3.5-mini MATH / PRM", "math_phi35"), ("R1 Qwen2.5-7B MATH / PRM", "r1_math_qwen7b_prm"),
           ("R1 Qwen2.5-7B MATH / judge", "r1_math_qwen7b_judge"), ("R2 Qwen2.5-1.5B GSM8K / PRM", "r2_gsm8k_qwen15_prm"),
           ("R2 Qwen2.5-1.5B GSM8K / judge", "r2_gsm8k_qwen15_judge"),
           ("R3 Qwen2.5-Math-1.5B GSM8K / PRM", "r3_gsm8k_qwenmath15_prm"),
           ("R3 Qwen2.5-Math-1.5B GSM8K / judge", "r3_gsm8k_qwenmath15_judge"),
           ("R4 deepseek-math-7b MATH / PRM$^\\dagger$", "r4_math_dsmath7b_prm")]
G_RUNS = [(f"G{g} {lab} / {dict(QPRM='Qwen PRM', Sky='Skywork PRM')[c]}", f"{d}_{c.lower()}") for g, lab, d in (
    ("2", "Qwen2.5-1.5B MATH", "g2_qwen15"), ("2", "Phi-3.5-mini MATH", "g2_phi35"), ("3", "Qwen2.5-1.5B n32", "g3_qwen15"),
    ("3", "Qwen2.5-7B n32", "g3_qwen7b"), ("4", "Qwen2.5-7B Olympiad", "g4_qwen7b")) for c in ("QPRM", "Sky")]
S_RUNS = [("S1 Qwen2.5-Coder-7B code / unit tests", "s1_code_ut")] + [
    (f"S{g} {lab} / {dict(QPRM='Qwen PRM', Sky='Skywork PRM')[c]}", f"{d}_{c.lower()}") for g, lab, d in (
        ("1", "Qwen2.5-Coder-7B code", "s1_code"), ("2", "Qwen2.5-14B-AWQ MATH", "s2_qwen14b"),
        ("3", "Llama-3.1-8B MATH", "s3_llama8b"), ("4", "Mistral-7B MATH", "s4_mistral7b")) for c in ("QPRM", "Sky")]


def fig5() -> None:
    """Stage 87 (amendment 9), eps = 0.2: learned checker-free loop, share loop, VC-loop and the hybrid, against
    generator calls (top) and FLOPs (bottom)."""
    runs = [(lab, d) for lab, d in HY_RUNS if d in ("math_qwen15_prm", "r1_math_qwen7b_prm", "r2_gsm8k_qwen15_prm")]
    runs += [(lab, d) for lab, d in G_RUNS if d.endswith("_qprm") and (ROOT / "results/hybrid" / d / "summary.json").exists()][:3]
    fig, axs = plt.subplots(2, len(runs), figsize=(7.0, 3.4), sharey=True, squeeze=False)
    for j, (label, d) in enumerate(runs):
        s = json.loads((ROOT / "results/hybrid" / d / "summary.json").read_text())
        r, rho = s["rules"], s["rho"]
        for i, flops in enumerate((False, True)):
            ax = axs[i, j]
            for fam, col, mk, name in (("ac@", "0.6", "o", "share loop"), ("lac@", "0.2", "o", "learned free loop"),
                                       ("vc_loop@", "#3b7d3b", "^", "VC-loop"), ("hyb@", "#b5452a", "D", "hybrid")):
                ks = sorted((k for k in r if k.startswith(fam)), key=lambda k: r[k]["calls"])
                ax.plot([r[k]["calls"] + flops * rho * r[k]["checks"] for k in ks], [r[k]["coverage"] for k in ks],
                        marker=mk, ms=2.5, lw=1, color=col, label=name)
            ax.tick_params(labelsize=6)
            ax.set_xlim(left=0)
            if i == 0:
                t = label.replace(" / Qwen PRM", " / QPRM").replace(" MATH", "\nMATH").replace(" GSM8K", "\nGSM8K")
                ax.set_title(t.replace(" Olympiad", "\nOlympiad").replace("Qwen2.5-", "Q-").replace("Phi-3.5-mini", "Phi-3.5"),
                             fontsize=5.5)
            ax.set_xlabel("FLOPs (gen. calls)" if flops else "generator calls", fontsize=6)
    for i in range(2):
        axs[i, 0].set_ylabel(r"answered at $\varepsilon=0.2$", fontsize=7)
    axs[1, 0].legend(fontsize=5.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "paper2/figures/fig5_hybrid.pdf")


def hyb_tables() -> None:
    """Stage 87 rows for paper2/main.tex (Table hyb), written between %HYBROWS markers; G runs if present."""
    import re
    f = lambda g: f"${g['gain']:+.3f}$ [${g['ci95'][0]:+.2f}$, ${g['ci95'][1]:+.2f}$]"  # noqa: E731
    b = lambda g: ("\\textbf{" + f(g) + "}") if g["ci95"][0] > 0 or g["ci95"][1] < 0 else f(g)  # noqa: E731
    rs = lambda v: ("$\\infty$" if v["rho_star"] == float("inf") else f"{v['rho_star']:+.2f}") + (  # noqa: E731
        " [" + ", ".join("$\\infty$" if x == float("inf") else f"{x:+.2f}" for x in v["ci95"]) + "]")
    rows = []
    for lab, d in HY_RUNS + G_RUNS + S_RUNS:
        p = ROOT / "results/hybrid" / d / "summary.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text())
        R, G, rho = s["rules"], s["gains"], s["rho"]
        lk = [k for k in R if k.startswith("lac@")]
        best = max(lk, key=lambda k: R[k]["coverage"])
        v, h = R["vc_loop@4"], R["hyb@4"]
        if d.startswith(("g2", "s")) and not rows[-1].startswith("\\midrule") and not any(r.startswith(d[0].upper()) for r in rows):
            rows.append("\\midrule")
        rows.append(f"{lab} & {s['accuracy']:.2f} & {v['coverage']:.3f} ({v['calls'] * (1 + rho):.1f}) & "
                    f"{h['coverage']:.3f} ({h['calls'] + rho * h['checks']:.1f}) & {R[best]['coverage']:.3f} ({R[best]['calls']:.1f}) & "
                    f"{b(G['vc-lac(calls)'])} & {b(G['vc-lac(flops)'])} & {b(G['hyb-lac(flops)'])} & {b(G['hyb-vc(flops)'])} & "
                    f"{rs(s['break_even']['vc'])} ({rho:.2f})\\\\")
    grows = []
    hg = json.loads((ROOT / "results/certified_consistency/hypotheses_g.json").read_text())
    names = {d: lab for lab, d in G_RUNS + S_RUNS}
    pf = lambda x: "pass" if x else "fail"  # noqa: E731
    gb = lambda x: b({"gain": x[0], "ci95": x[1:]})  # noqa: E731
    for d, v in hg.items():
        if d == "decision":
            continue
        if d.startswith("s") and not any(r.startswith("S") for r in grows):
            grows.append("\\midrule")
        if v in ("missing", "pending"):
            why = ("pending: analysis not finished in this version" if d.startswith("s") else
                   "pending: Skywork re-scoring (round 6) not finished in this version" if d.endswith("_sky") else
                   "checker scores complete; analysis not finished in this version")
            grows.append(names[d] + " & \\multicolumn{7}{l}{" + why + "}\\\\")
            continue
        h16, h17, h18 = v["H16'"], v["H17'"], v["H18' max P(viol) lac"]
        dag = "$^\\ddagger$" if v.get("relaunched") else ""
        grows.append(f"{names[d]}{dag} & {v['accuracy']:.2f} & {' / '.join(pf(v[h]) if h in v else '-' for h in ('H16', 'H17', 'H18'))} & {gb(h16)} & "
                     f"{gb(h17)} & {pf(h18 <= .1)} & {gb(v['H19 hyb-vc(flops)'])} & "
                     f"{pf(v['H19'])} / {pf(v['H20 max P(viol) hyb'] <= .1)}\\\\")
    crows = []      # Table conf, lower block: stage 81 hypotheses on the G2-G4 (Qwen PRM) and scale-up pairs
    hc = json.loads((ROOT / "results/certified_consistency/hypotheses.json").read_text())
    for st in ("confirmatory G2-G4", "confirmatory scale-up"):
        for d, v in hc.get(st, {}).items():
            if st.endswith("scale-up") and not any(r.startswith("S") for r in crows):
                crows.append("\\midrule")
            h8 = next(v[k] for k in v if k.startswith("H8 wvote@3-vote@"))
            acc = json.loads((ROOT / "results/hybrid" / d / "summary.json").read_text())["accuracy"]   # after grouping
            crows.append(f"{names[d]} & {acc:.2f} & {gb(v['H5 combo@3-wvote@3'])} & {gb(v['H6 wvote@3-vote@3'])} & "
                         f"{gb(v['H11 wvotek@3-vote@3'])} & {v['H7 max P(risk>eps)'][0]:.3f} & "
                         f"{v['H12 P(viol) single/car/vc'][0]:.2f} / {v['H15 P(viol) loop/vc_loop'][0]:.2f} & "
                         f"{gb(v['H15 loop-car'])} & {gb(h8)}\\\\")
    tex = ROOT / "paper2/main.tex"
    t = tex.read_text(encoding="utf-8")
    t = re.sub(r"%CONFG-BEGIN\n.*?%CONFG-END", lambda m: "%CONFG-BEGIN\n" + "\n".join(crows) + "\n%CONFG-END", t, flags=re.S)
    t = re.sub(r"%GROWS-BEGIN\n.*?%GROWS-END", lambda m: "%GROWS-BEGIN\n" + "\n".join(grows) + "\n%GROWS-END", t, flags=re.S)
    t = re.sub(r"%HYBROWS-BEGIN\n.*?%HYBROWS-END", lambda m: "%HYBROWS-BEGIN\n" + "\n".join(rows) + "\n%HYBROWS-END", t,
               flags=re.S)
    tex.write_text(t, encoding="utf-8")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["hybrid"]:
        fig5()
        hyb_tables()
        sys.exit()
    if sys.argv[1:] == ["tables"]:
        tables()
    elif sys.argv[1:] == ["cc"]:
        fig2()
        fig3()
    elif sys.argv[1:] == ["ac"]:
        fig4()
    else:
        main()
