"""Batch benchmark, two strictly separated parts.

ARCHIVED REPLAY: committed RAGTruth score tables (results/riskcontrol/scores*.csv: real responses of six archive
generators, human hallucination labels, verifier scores computed by scripts 70/73). Policies are evaluated exactly
over all uniformly random candidate orders (choke.theory), no sampling. No generation happens here.

LIVE GENERATION: new runs of the live A/B engine on the curated questions, stored in SQLite. Their metrics use only
human labels entered against the independent reference answers; unlabelled runs are counted but never scored.
"""
from __future__ import annotations

from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from . import theory as T

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {"lettucedetect": ROOT / "results" / "riskcontrol" / "scores.csv",
            "minicheck": ROOT / "results" / "riskcontrol" / "scores_minicheck.csv"}


def _d1(n: int, m: int, k: int) -> float:
    """P(some later draw passes | first draw rejected), K-1 more draws from the n-1 left."""
    if k <= 1 or n <= 1 or m >= n:   # m == n: a first draw is never rejected
        return 0.0
    kk = min(k - 1, n - 1)
    return 1 - comb(n - 1 - m, kk) / comb(n - 1, kk)


def _per_source(rows: list, k: int) -> np.ndarray:
    """Per source: [baseline wrong, choke deliver, choke deliver wrong, baseline wrong & choke delivers correct,
    baseline correct & choke delivers wrong, baseline correct & choke abstains, expected calls]."""
    out = []
    for _, n, m, h, e in rows:
        d, d1 = T.g(n, m, k), _d1(n, m, k)
        rej_wrong, rej_right = e - h, (n - m) - (e - h)
        calls = sum(comb(n - m, j) / comb(n, j) for j in range(min(k, n)))
        out.append([e / n, d, d * h / m if m else 0.0,
                    rej_wrong / n * d1 * ((m - h) / m if m else 0),
                    rej_right / n * d1 * (h / m if m else 0),
                    rej_right / n * (1 - d1), calls])
    return np.array(out)


def _metrics(a: np.ndarray) -> dict:
    s = a.mean(0)
    base_wrong, cover, dwrong = s[0], s[1], s[2]
    return {"baseline_halluc": base_wrong, "choke_delivered_halluc": dwrong / cover if cover else None,
            "choke_coverage": cover, "choke_abstention": 1 - cover,
            "recovery": s[3] / base_wrong if base_wrong else None,
            "corruption": s[4] / (1 - base_wrong) if base_wrong < 1 else None,
            "correct_withheld": s[5] / (1 - base_wrong) if base_wrong < 1 else None,
            "generator_calls": s[6], "verifier_calls": s[6]}


def archive_replay(detector: str = "lettucedetect", tau: float = 0.86, cap: int = 3, n_boot: int = 1000,
                   seed: int = 0) -> dict:
    df = pd.read_csv(ARCHIVES[detector])
    rows = T.pools(df, tau)
    a = _per_source(rows, cap)
    point = _metrics(a)
    rng = np.random.default_rng(seed)
    boots = [_metrics(a[rng.integers(0, len(a), len(a))]) for _ in range(n_boot)]
    ci = {k: [float(np.quantile([b[k] for b in boots if b[k] is not None], q)) for q in (0.025, 0.975)]
          for k in point if point[k] is not None}
    z = T.capped_law(rows, cap)
    return {"kind": "archived_replay", "detector": detector, "threshold": tau, "cap": cap,
            "source_file": str(ARCHIVES[detector].relative_to(ROOT)), "n_sources": len(rows), "n_candidates": len(df),
            "generators": sorted(df["model"].unique()), "tasks": sorted(df["task"].unique()),
            "metrics": point, "bootstrap_95ci_over_sources": ci,
            "theory": {"R1": z["r1"], "RK": z["rk"], "C1": z["c1"], "CK": z["ck"], "mix": z["mix"], "late": z["late"],
                       "nesting_bounds": T.nesting_bounds(z["c1"], z["r1"], z["ck"]),
                       "projection_bounds": T.projection_bounds(z, cap)},
            "assumptions": T.validate_assumptions(df, cap),
            "not_measured": {"tokens": "the archive tables hold no token counts",
                             "latency": "the archive holds no timings"},
            "notes": ["Exact expectation over uniformly random candidate orders; the baseline delivers a uniformly "
                      "random first candidate. Refusals were excluded from the archive by RAGTruth's labelling.",
                      "Bootstrap intervals are statistical (resampling sources); the theory bounds are "
                      "identification intervals (no sampling error)."]}


def live_summary(runs: list) -> dict:
    """Metrics over stored live runs. Hallucination-type rates use only human-labelled runs."""
    done = [r for r in runs if r["choke_status"]]
    lab = [r for r in done if r["label_baseline"] and r["label_choke"]]

    def rate(xs, pred):
        return (sum(map(pred, xs)) / len(xs)) if xs else None
    released = [r for r in lab if r["choke_status"] == "released_gate_passed"]
    base_sub = [r for r in lab if r["baseline_status"] == "delivered_unchecked"]
    bad = ("incorrect", "unsupported")
    base_bad = [r for r in lab if r["label_baseline"] in bad]
    base_good = [r for r in lab if r["label_baseline"] == "correct"]
    toks = lambda k: [r[k] for r in done if r[k] is not None]  # noqa: E731
    ms = lambda k: [r[k] for r in done if r[k] is not None]  # noqa: E731
    return {"kind": "live_generation", "runs": len(runs), "completed": len(done), "human_labelled": len(lab),
            "status_counts": {s: sum(r["choke_status"] == s for r in done) for s in {r["choke_status"] for r in done}},
            "baseline_status_counts": {s: sum(r["baseline_status"] == s for r in done)
                                       for s in {r["baseline_status"] for r in done}},
            "baseline_halluc_among_substantive": rate(base_sub, lambda r: r["label_baseline"] in bad),
            "choke_delivered_halluc": rate(released, lambda r: r["label_choke"] in bad),
            "choke_coverage": rate(done, lambda r: r["choke_status"] == "released_gate_passed"),
            "choke_abstention": rate(done, lambda r: r["choke_status"] == "abstained"),
            "recovery": rate(base_bad, lambda r: r["label_choke"] == "correct"),
            "corruption": rate(base_good, lambda r: r["label_choke"] in bad),
            "mean_tokens": {"baseline": np.mean(toks("baseline_tokens")) if toks("baseline_tokens") else None,
                            "choke": np.mean(toks("choke_tokens")) if toks("choke_tokens") else None},
            "mean_latency_ms": {"baseline": np.mean(ms("baseline_ms")) if ms("baseline_ms") else None,
                                "choke": np.mean(ms("choke_ms")) if ms("choke_ms") else None},
            "note": "Small curated set: descriptive only, no statistical claim. Labels are human judgements "
                    "against the independent reference answer."}
