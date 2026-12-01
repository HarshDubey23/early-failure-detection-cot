"""Stage 89 (CPU, ~10 min): why a stage-81 gain can have its point estimate outside its interval.

Stage 81 reports a gain as [mean, 2.5%, 97.5%] over its two-level bootstrap replicates. When fewer than 2.5% of the
replicates differ from the rest, the mean lies outside the percentile interval. This replays stage 81's random
sequence exactly (same seed and call order, eps = 0.1, 0.15, 0.2) and prints the replicate distribution of one gain
at eps = 0.2, with the two rules' coverages on the outlying replicates.

Usage: python scripts/89_bootstrap_outliers.py --samples <samples.jsonl> --checker prm --gain wvotek@3-vote@3 \
           --out results/certified_consistency/r3_gsm8k_qwenmath15_prm/bootstrap_outliers.md
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s81", ROOT / "scripts/81_certified_consistency.py")
s81 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s81)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--checker", default="prm")
    ap.add_argument("--gain", default="wvotek@3-vote@3")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rule_a, rule_b = args.gain.split("-")
    data = s81.load(Path(args.samples), args.checker, "math")
    n_q = len(data["F"])
    rng = np.random.default_rng(81)                 # as stage 81's main()
    allq = np.arange(n_q)
    for eps in s81.EPS[:3]:                         # 0.1, 0.15, 0.2: replay the sequence up to eps = 0.2
        for _ in range(s81.N_REP):
            s81.replicate(data, allq, eps, rng)
        two = [s81.replicate(data, rng.integers(0, n_q, n_q), eps, rng) for _ in range(s81.N_REP)]
    diff = np.array([o[rule_a][1] - o[rule_b][1] for o in two])
    mean, lo, hi = s81.interval(diff)
    odd = np.flatnonzero(np.abs(diff - np.median(diff)) > 1e-9)
    lines = [f"# Bootstrap distribution of {args.gain} at eps 0.2 (stage 81 replay)", "",
             f"samples: {args.samples}, checker {args.checker}, {len(diff)} two-level replicates", "",
             f"mean {mean:+.4f}, 2.5% {lo:+.4f}, 97.5% {hi:+.4f}, median {np.median(diff):+.4f}",
             f"replicates differing from the median: {len(odd)} of {len(diff)}", ""]
    lines += [f"- replicate {j}: {rule_a} coverage {two[j][rule_a][1]:.4f}, {rule_b} coverage {two[j][rule_b][1]:.4f}"
              for j in odd]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
