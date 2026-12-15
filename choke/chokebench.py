"""ChokeBench v1 (results/chokebench, same file as the Hugging Face dataset Harsharhs/ChokeBench) for the project page.

Per open failed trace (not capability-limited, v_0 > 1/8, the released scorer's rule): the success rate v_k of the
generator's continuations from every prefix k, its Jeffreys 95% interval, the PRM score per step, the human first
error, and the posterior over the choke point (the step where v drops most, v_n = 0), computed exactly as
chokebench_score.py does (Jeffreys draws, seed 0). The localiser table is the paper-protocol summary.csv.
"""
from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import beta

DIR = Path(__file__).resolve().parents[1] / "results" / "chokebench"
DELTA, N_POST = 0.125, 2000


@lru_cache(maxsize=1)
def traces() -> list[dict]:
    rng = np.random.default_rng(0)
    out = []
    for line in (DIR / "chokebench_v1.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        s, c = np.array(r["successes"], float), np.array(r["continuations"], float)
        if r["capability_limited"] or s[0] / c[0] <= DELTA:
            continue
        draws = np.hstack([rng.beta(s + 0.5, c - s + 0.5, size=(N_POST, len(s))), np.zeros((N_POST, 1))])
        post = np.bincount(np.argmax(draws[:, :-1] - draws[:, 1:], axis=1), minlength=len(s)) / N_POST
        out.append({**{k: r[k] for k in ("trace_id", "generator", "n_steps", "human_first_error", "successes",
                                          "continuations", "mean_continuation_tokens", "prm")},
                    "v": (s / c).round(4).tolist(),
                    "v_lo": beta.ppf(.025, s + .5, c - s + .5).round(4).tolist(),
                    "v_hi": beta.ppf(.975, s + .5, c - s + .5).round(4).tolist(),
                    "choke_posterior": post.round(4).tolist(),
                    "choke_step": int(np.argmax(post)) + 1})
    return out


LOCALISERS = {"human_first_error": "Human first error", "prm_largest_drop": "PRM: largest drop",
              "prm_first_below_0.5": "PRM: first step < 0.5", "prm_min": "PRM: minimum",
              "learned_localiser": "Learned (held-out model)", "gen_max_token_nll": "Max token NLL",
              "gen_max_token_entropy": "Max token entropy", "uniform_random": "Random step",
              "first_step": "First step (= restart)", "last_step": "Last step",
              "oracle_decisive_split": "Oracle choke point"}


@lru_cache(maxsize=1)
def summary() -> list[dict]:
    num = lambda x: float(x) if x not in ("", None) else None  # noqa: E731
    rows = [r for r in csv.DictReader((DIR / "summary.csv").open(encoding="utf-8")) if r["generator"] == "pooled"]
    return [{"key": r["localiser"], "name": LOCALISERS.get(r["localiser"], r["localiser"]), "n": int(r["n_traces"]),
             **{k: num(r[k]) for k in r if k not in ("generator", "localiser", "n_traces")}} for r in rows]
