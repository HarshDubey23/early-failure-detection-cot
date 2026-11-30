"""Stage 75 (CPU, ~1 min): retry inflation. Among outputs a checker passes, how many are wrong on the first
attempt versus on a retry that follows a rejected attempt? Two domains, question-clustered bootstrap CIs.

  Document QA   RAGTruth, 6 generators, human hallucination labels; checker = LettuceDetect (tau = 0.5);
                a retry = another generator on the same source, in every order.
  Reasoning     MATH / GSM8K rollouts (Run C, Run D), independent full samples from the question;
                checker = agreement with the plurality answer of samples not used as attempts (label-free);
                wrong = final answer differs from gold.

Also: failure correlation within vs across model families (RAGTruth).

Output: results/inflation/summary.json, results/inflation/summary.md
"""
from __future__ import annotations

import glob
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "inflation"
TAU, N_BOOT, ATTEMPTS = 0.5, 1000, 4


def rag_rows() -> pd.DataFrame:
    """One row per (question, first, second) generator pair: did each pass, was each wrong."""
    d = pd.read_csv(ROOT / "results" / "riskcontrol" / "scores.csv")
    fam = lambda m: "llama-2" if "llama" in m.lower() else m  # noqa: E731
    rows = []
    for sid, g in d.groupby("source_id"):
        for (_, a), (_, b) in itertools.permutations(g.iterrows(), 2):
            rows.append({"q": sid, "pass1": a.score < TAU, "wrong1": a.halluc, "pass2": b.score < TAU,
                         "wrong2": b.halluc, "same_family": fam(a.model) == fam(b.model)})
    return pd.DataFrame(rows)


def math_rows() -> pd.DataFrame:
    """Chains of ATTEMPTS samples per problem; checker = agreement with the plurality of the held-back samples."""
    rows = []
    files = glob.glob(str(ROOT / "data/external/run_d/rollouts.*.jsonl")) + glob.glob(str(ROOT / "results/run_c/rollouts.*.jsonl"))
    for f in files:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("cut", 0) != 0 or r.get("k", 0) != 0:
                continue                                    # only samples that start from the bare question
            A, C = r["answers"], r["correct"]
            for seed in range(5):
                order = np.random.default_rng(seed).permutation(len(A))[:ATTEMPTS]
                ref = Counter(a for j, a in enumerate(A) if j not in order and a is not None)
                top = ref.most_common(1)[0][0] if ref else None
                for k, i in enumerate(order):
                    rows.append({"q": f"{Path(f).name}:{r.get('problem_id', r.get('trace_id'))}", "chain": seed,
                                 "k": k, "pass": A[i] is not None and A[i] == top, "wrong": not C[i]})
    return pd.DataFrame(rows)


def prm_rows(path: Path, tau: float) -> pd.DataFrame:
    """Same chains as math_rows, but the checker is a process reward model: pass = weakest step >= tau.
    Input: the Kaggle PRM run (Qwen2.5-1.5B-Instruct on MATH-500, Math-Shepherd PRM)."""
    d = pd.read_json(path, lines=True)
    rows = []
    for pid, g in d.groupby("problem_id"):
        g = g.sort_values("k")
        for seed in range(5):
            order = np.random.default_rng(seed).permutation(len(g))[:ATTEMPTS]
            for k, i in enumerate(order):
                r = g.iloc[i]
                rows.append({"q": pid, "chain": seed, "k": k, "pass": r.prm_min >= tau, "wrong": not r.correct})
    return pd.DataFrame(rows)


def math_first_vs_retry(m: pd.DataFrame) -> tuple:
    """Per chain: the first passing attempt, split by whether it was attempt 1 or a retry."""
    first = m[m["pass"]].sort_values("k").groupby(["q", "chain"]).head(1)
    return first[first.k == 0], first[first.k > 0]


def boot(df: pd.DataFrame, stat, rng) -> list:
    qs = df.q.unique()
    idx = {q: i for q, i in df.groupby("q").indices.items()}
    vals = []
    for _ in range(N_BOOT):
        pick = rng.choice(qs, len(qs))
        vals.append(stat(df.iloc[np.concatenate([idx[q] for q in pick])]))
    return [round(float(v), 4) for v in np.quantile(vals, [0.025, 0.975])]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(75)
    r = rag_rows()
    rag_first = lambda x: x[x.pass1].wrong1.mean()  # noqa: E731
    rag_retry = lambda x: x[~x.pass1 & x.pass2].wrong2.mean()  # noqa: E731
    m = math_rows()
    m1, mr = math_first_vs_retry(m)
    mfirst = lambda x: math_first_vs_retry(x)[0].wrong.mean()  # noqa: E731
    mretry = lambda x: math_first_vs_retry(x)[1].wrong.mean()  # noqa: E731
    fam = {}
    for same, g in r.groupby("same_family"):
        key = "same_family" if same else "cross_family"
        fam[key] = {"p_wrong2_given_wrong1": round(float(g[g.wrong1 == 1].wrong2.mean()), 4),
                    "p_wrong_given_retry_pass": round(float(rag_retry(g)), 4), "n_pairs": int(len(g))}
    s = {
        "document_qa": {"first": round(float(rag_first(r)), 4), "first_ci": boot(r, rag_first, rng),
                        "retry": round(float(rag_retry(r)), 4), "retry_ci": boot(r, rag_retry, rng),
                        "n_questions": int(r.q.nunique()), "checker": "LettuceDetect-base, tau 0.5",
                        "labels": "human (RAGTruth)"},
        "reasoning": {"first": round(float(m1.wrong.mean()), 4), "first_ci": boot(m, mfirst, rng),
                      "retry": round(float(mr.wrong.mean()), 4), "retry_ci": boot(m, mretry, rng),
                      "n_questions": int(m.q.nunique()), "checker": "plurality agreement (label-free)",
                      "labels": "gold final answer"},
        "failure_correlation": fam,
    }
    prm = OUT / "prm_samples.jsonl"
    if prm.exists():                      # second, independent checker: a process reward model
        s["reasoning_prm"] = {}
        for tau in (0.3, 0.5, 0.7):
            p = prm_rows(prm, tau)
            p1, pr = math_first_vs_retry(p)
            s["reasoning_prm"][str(tau)] = {"first": round(float(p1.wrong.mean()), 4), "first_ci": boot(p, mfirst, rng),
                                            "retry": round(float(pr.wrong.mean()), 4), "retry_ci": boot(p, mretry, rng),
                                            "n_first": int(len(p1)), "n_retry": int(len(pr)), "n_questions": int(p.q.nunique()),
                                            "checker": f"Math-Shepherd PRM, weakest step >= {tau}"}
    (OUT / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    md = ["# Retry inflation (exploratory)", "",
          "Share of checker-passed outputs that are wrong: first attempt vs a retry after a rejection. 95% CIs from a "
          f"{N_BOOT}-sample bootstrap over questions.", "", "| domain | first attempt | retry | questions |", "|---|---|---|---|"]
    for k in ("document_qa", "reasoning"):
        x = s[k]
        md.append(f"| {k} | {x['first']:.3f} [{x['first_ci'][0]:.3f}, {x['first_ci'][1]:.3f}] | "
                  f"{x['retry']:.3f} [{x['retry_ci'][0]:.3f}, {x['retry_ci'][1]:.3f}] | {x['n_questions']} |")
    for tau, x in s.get("reasoning_prm", {}).items():
        md.append(f"| reasoning, PRM checker (tau {tau}) | {x['first']:.3f} [{x['first_ci'][0]:.3f}, {x['first_ci'][1]:.3f}] | "
                  f"{x['retry']:.3f} [{x['retry_ci'][0]:.3f}, {x['retry_ci'][1]:.3f}] | {x['n_questions']} |")
    md += ["", "Failure correlation (RAGTruth): " + json.dumps(fam)]
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
