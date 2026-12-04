"""Exact probability of certifying two nested retry caps at a shared label budget."""
import argparse
import csv
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import binom

from audit_label_budget import BUDGETS, CUTOFFS, DETECTORS, TAIL, TARGETS, g, groups


def moments(rows, low_cap):
    low_moments, high_moments = (
        np.array([(sum(w * g(n, m, k) for w, n, m, h in rows)),
                  (sum((w * g(n, m, k) * h / m) for w, n, m, h in rows if m))])
        for k in (low_cap, 3)
    )
    c1, a1 = low_moments
    c3, a3 = high_moments
    assert 0 < c1 <= c3 + 1e-12 and c3 <= 1 + 1e-12
    if abs(c1 - c3) <= 1e-12:
        assert abs(a1 - a3) <= 1e-12
        return 1., a1/c1, 0., a1/c1
    assert -1e-12 <= a3 - a1 <= c3 - c1 + 1e-12
    return c1 / c3, a1 / c1, np.clip((a3-a1) / (c3-c1), 0, 1), a3 / c3


@lru_cache(maxsize=None)
def rule(n, target):
    """Safe (+1), unsafe (-1), or abstain (0). Bonferroni for a cap pair."""
    k = np.arange(n + 1)
    safe = binom.cdf(k, n, target) <= TAIL / 2
    unsafe = binom.sf(k - 1, n, target) <= TAIL / 2
    assert not np.any(safe & unsafe)
    return safe.astype(int) - unsafe.astype(int)


def side(r, target):
    return 1 if r < target - 1e-12 else -1 if r > target + 1e-12 else 0


def shared(B, target, w, p, late, r):
    truth = np.array([side(p, target), side(r, target)])
    ret = np.zeros(4)
    for M, pm in enumerate(binom.pmf(np.arange(B + 1), B, w)):
        if not pm:
            continue
        nlate = B - M
        early_dec = rule(M, target)[:, None]
        total_e = np.arange(M + 1)[:, None] + np.arange(nlate + 1)[None, :]
        top_dec = rule(B, target)[total_e]
        probs = (pm * binom.pmf(np.arange(M+1), M, p)[:, None]
                 * binom.pmf(np.arange(nlate+1), nlate, late)[None, :])
        ret += [np.sum(probs * ((early_dec == truth[0]) & (top_dec == truth[1]))) if all(truth) else 0.,
                np.sum(probs * (((early_dec == 1) & (truth[0] != 1)) | ((top_dec == 1) & (truth[1] != 1)))),
                np.sum(probs * (((early_dec == -1) & (truth[0] != -1)) | ((top_dec == -1) & (truth[1] != -1)))),
                probs.sum()]
    assert abs(ret[3] - 1.) < 1e-10
    assert max(ret[1:3]) <= TAIL + 1e-10
    return ret[:3]


def separate(B, target, p, r):
    def stats(n, risk):
        a = rule(n, target)
        v = binom.pmf(np.arange(n + 1), n, risk)
        t = side(risk, target)
        return np.array([(v[a == t].sum() if t else 0.),
                         (v[a == 1].sum() if t != 1 else 0.),
                         (v[a == -1].sum() if t != -1 else 0.)])
    def calc(a):
        low, top = stats(a, p), stats(B-a, r)
        return [low[0] * top[0], *(1-(1-low[1:])*(1-top[1:]))]
    balanced = calc(B // 2)
    outcomes = [calc(a) for a in range(B+1)]
    optimum = max(range(B+1), key=lambda a: outcomes[a][0])
    assert max(balanced[1:]) <= TAIL + 1e-10
    return balanced, outcomes[optimum], optimum


def brute_check():
    """Independent four-category multinomial enumeration at a nontrivial n."""
    B, target, w, p, late = 27, .2, .79, .04, .08
    base = (w*p, w*(1-p), (1-w)*late, (1-w)*(1-late))
    r = w*p + (1-w)*late
    mass = 0.
    for ew in range(B+1):
        for ec in range(B-ew+1):
            for lw in range(B-ew-ec+1):
                lc = B - ew - ec - lw
                if rule(ew+ec, target)[ew] == rule(B, target)[ew+lw] == 1:
                    mass += math.comb(B, ew)*math.comb(B-ew, ec)*math.comb(B-ew-ec, lw) * math.prod(
                        a**j for a, j in zip(base, (ew, ec, lw, lc)))
    conditional = shared(B, target, w, p, late, r)[0]
    assert 0 < conditional < 1 and abs(conditional-mass) < 1e-12


def candidates(args):
    if args.fresh is None:
        for model, file in DETECTORS:
            for cutoff in CUTOFFS:
                yield model, cutoff, groups(args.input/file, cutoff)
        return
    pool = [json.loads(row) for row in args.fresh.read_text().splitlines()]
    assert len(pool) == 48 == len({x['id'] for x in pool})
    assert all(len(x['candidates']) == 4 for x in pool)
    scores = [z['score'] for x in pool for z in x['candidates'] if z['valid']]
    for q, cutoff in zip(("q25","q50","q75"),np.quantile(scores,[.25,.5,.75])):
        rows = []
        for x in pool:
            accepted = [z for z in x['candidates'] if z['valid'] and z['score'] >= cutoff]
            rows.append((1/len(pool),4,len(accepted),sum(z['wrong'] for z in accepted)))
        yield "Qwen1.5B-SQuAD-"+q, cutoff, rows

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=Path("input"))
    parser.add_argument("--out", type=Path, default=Path("out/multicap.csv"))
    parser.add_argument("--fresh", type=Path)
    args = parser.parse_args()
    brute_check()
    records = []
    for model, cutoff, rows in candidates(args):
        for early in (1, 2):
            w, p, late, r = moments(rows, early)
            for target in TARGETS:
                for budget in BUDGETS:
                    re = shared(budget, target, w, p, late, r)
                    half, oracle, opt = separate(budget, target, p, r)
                    records.append(dict(detector=model, cutoff=cutoff, cap_pair=f"{early}+3",
                                        target=target, budget=budget, telemetry_mix=w, low_risk=p,
                                        late_risk=late, max_risk=r, per_test_tail=TAIL/2,
                                        shared_both_correct=re[0], separate_both_correct=half[0],
                                        oracle_separate_both_correct=oracle[0],
                                        oracle_allocated_to_low=opt, shared_any_false_safe=re[1],
                                        shared_any_false_unsafe=re[2], separate_any_false_safe=half[1],
                                        separate_any_false_unsafe=half[2],
                                        oracle_any_false_safe=oracle[1], oracle_any_false_unsafe=oracle[2]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    av=lambda key: np.mean([row[key] for row in records])
    for k in ("separate_both_correct", "oracle_separate_both_correct"):
        indices=[x for x in records if x["shared_both_correct"] > x[k] + .001]
        largest=max(records, key=lambda x:x["shared_both_correct"]-x[k])
        print(k, "mean", av(k), "shared", av("shared_both_correct"), "wins", len(indices), "/",len(records))
        print("  best gain", largest)
    print("max any false safe/unsafe", *(max(x[k] for x in records)
          for k in ("shared_any_false_safe", "shared_any_false_unsafe")))


if __name__ == "__main__":
    main()
