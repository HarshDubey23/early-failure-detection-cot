"""Risk transfer from first answers to a capped generate-verify-retry loop, and exact audit decisions.

Setting (finite pool, uniform ordering): each source x has a fixed pool of n_x candidates; m_x pass the gate (score
< tau), h_x of those are wrong. The loop draws candidates in a uniformly random order without replacement and
delivers the first that passes, stopping after K draws (same tau at every draw: a prefix-invariant first-acceptance
rule). Then, exactly,

    P(deliver | x)       = g(n, m, K) = 1 - C(n-m, K) / C(n, K)
    P(deliver wrong | x) = g(n, m, K) * h / m            (the delivered answer is uniform over the passing ones)

Transfer identity: R_K = mix * R_1 + (1 - mix) * L with mix = C_1 / C_K, where C_k is coverage at cap k, R_1 the
first-answer risk and L the risk of the deliveries a first attempt would not have made ("late" deliveries).

* Nesting-only bounds use only that first deliveries are a subset of capped deliveries: L in [0, 1]. Sharp under
  nesting alone.
* Finite-pool projection bounds additionally use the pool-size histogram and K: a linear programme over pool laws
  with the same first-answer law (C_1, A_1 = C_1 R_1) and coverage C_K. Sharp for that information.
* Paired-policy identification: labelling the capped policy's own deliveries (paired with first deliveries on the
  same sources) point-identifies R_K and L.

These are IDENTIFICATION intervals: what the population quantities allow, with no sampling error. An exact binomial
audit on n independently drawn labelled deliveries gives a STATISTICAL decision and Clopper-Pearson interval.
The research scripts this mirrors are in research/retry-label-budget/ (cross-checked in tests).
"""
from __future__ import annotations

from collections import Counter
from math import comb

import numpy as np
from scipy.optimize import linprog
from scipy.stats import beta, binom, chisquare


def g(n: int, m: int, k: int) -> float:
    k = min(k, n)
    return 1 - comb(n - m, k) / comb(n, k)


def pools(df, tau: float) -> list:
    """One row per source from an archive score table (columns source_id, score, halluc):
    (weight, n, m passing, h passing-and-wrong, e wrong in pool). Sources are equally weighted."""
    rows = []
    for _, grp in df.groupby("source_id"):
        ok = grp["score"].to_numpy() < tau
        bad = grp["halluc"].to_numpy().astype(int) == 1
        rows.append((len(grp), int(ok.sum()), int((ok & bad).sum()), int(bad.sum())))
    w = 1 / len(rows)
    return [(w, *r) for r in rows]


def capped_law(rows: list, k: int) -> dict:
    c1 = a1 = ck = wk = 0.0
    hist = Counter()
    for w, n, m, h, *_ in rows:
        assert 0 <= h <= m <= n and n >= 1, (n, m, h)
        f = g(n, m, k)
        c1 += w * m / n
        a1 += w * h / n
        ck += w * f
        wk += w * f * h / m if m else 0.0
        hist[n] += w
    out = {"cap": k, "c1": c1, "a1": a1, "ck": ck, "wk": wk, "hist": dict(hist),
           "r1": a1 / c1 if c1 else None, "rk": wk / ck if ck else None,
           "mix": c1 / ck if ck else None, "late": (wk - a1) / (ck - c1) if ck - c1 > 1e-12 else None}
    return out


def nesting_bounds(c1: float, r1: float, ck: float) -> tuple:
    a1 = c1 * r1
    return a1 / ck, (a1 + ck - c1) / ck


def projection_bounds(z: dict, k: int) -> tuple:
    """Sharp min/max of R_K over finite-pool laws with z's pool-size histogram, C_1, A_1 and C_K (LP, HiGHS).
    For fixed (n, m) every quantity is linear in h, so h in {0, m} (b in {0, 1}) spans the feasible set."""
    s = [(n, m, b) for n in sorted(z["hist"]) for m in range(n + 1) for b in (0, 1)]
    A = [[float(n == nn) for n, m, b in s] for nn in sorted(z["hist"])]
    A += [[m / n for n, m, b in s], [m * b / n for n, m, b in s], [g(n, m, k) for n, m, b in s]]
    rhs = [z["hist"][nn] for nn in sorted(z["hist"])] + [z["c1"], z["a1"], z["ck"]]
    obj = np.array([g(n, m, k) * b for n, m, b in s])
    out = []
    for sign in (1, -1):
        r = linprog(sign * obj, A_eq=A, b_eq=rhs, bounds=(0, None), method="highs")
        assert r.success, r.message
        out.append(float(np.clip(obj @ r.x / z["ck"], 0, 1)))
    return out[0], out[1]


def paired_identification(records: list) -> dict:
    """records: per source, dicts with first_delivered, first_wrong, capped_delivered, capped_wrong (bools), from
    running the first-answer policy and the capped policy on the same sources (shared first candidate).
    Point-identifies R_1, R_K and the late risk; reports nesting violations (a first delivery the capped policy
    did not also deliver, or delivered differently), which break the transfer identity."""
    fd = np.array([r["first_delivered"] for r in records], bool)
    fw = np.array([r["first_wrong"] for r in records], bool) & fd
    cd = np.array([r["capped_delivered"] for r in records], bool)
    cw = np.array([r["capped_wrong"] for r in records], bool) & cd
    viol = int((fd & ~cd).sum() + (fd & cd & (fw != cw)).sum())
    late = cd & ~fd
    return {"n_sources": len(records), "R1": fw.sum() / fd.sum() if fd.any() else None,
            "RK": cw.sum() / cd.sum() if cd.any() else None,
            "late_risk": (cw & late).sum() / late.sum() if late.any() else None,
            "C1": fd.mean() if len(fd) else None, "CK": cd.mean() if len(cd) else None,
            "nesting_violations": viol, "identified": viol == 0}


def clopper_pearson(x: int, n: int, level: float = 0.95) -> tuple:
    a = (1 - level) / 2
    lo = 0.0 if x == 0 else float(beta.ppf(a, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - a, x + 1, n - x))
    return lo, hi


def audit(errors: int, n: int, target: float, alpha: float = 0.025) -> dict:
    """Exact one-sided binomial decisions on n independently drawn, labelled deliveries of a FIXED policy:
    'safe' rejects H0: risk >= target; 'unsafe' rejects H0: risk <= target; otherwise 'undecided'."""
    if not (0 <= errors <= n and n >= 1 and 0 < target < 1 and 0 < alpha < 0.5):
        raise ValueError("need 0 <= errors <= n, n >= 1, 0 < target < 1, 0 < alpha < 0.5")
    p_safe = float(binom.cdf(errors, n, target))
    p_unsafe = float(binom.sf(errors - 1, n, target))
    decision = "safe" if p_safe <= alpha else "unsafe" if p_unsafe <= alpha else "undecided"
    return {"errors": errors, "n": n, "target": target, "alpha": alpha, "estimate": errors / n,
            "p_value_safe": p_safe, "p_value_unsafe": p_unsafe, "decision": decision,
            "cp_interval": clopper_pearson(errors, n, 1 - 2 * alpha), "kind": "statistical (exact binomial)"}


def validate_assumptions(df, k: int, orders: dict | None = None) -> list:
    """Checks for the finite-pool, uniform-ordering theorem on an archive table (and optional recorded orders:
    source_id -> list of response ids in the order they were tried)."""
    out = []
    sizes = df.groupby("source_id").size()
    dup = df.duplicated("response_id").any()
    multi = (df.groupby("response_id")[["score", "halluc"]].nunique() > 1).any().any()
    out.append({"check": "fixed pool: one score and one label per candidate", "ok": not dup and not multi,
                "detail": f"{len(df)} candidates, {len(sizes)} sources"})
    out.append({"check": f"pool size >= cap K={k}", "ok": bool((sizes >= k).all()),
                "detail": f"pool sizes {sorted(Counter(sizes).items())}"})
    out.append({"check": "same threshold at every attempt (prefix-invariant first acceptance)", "ok": True,
                "detail": "the loop-level bar is one tau for all attempts"})
    if orders is None:
        out.append({"check": "uniform ordering", "ok": True,
                    "detail": "no recorded order: the replay averages exactly over all orders (holds by design)"})
    else:
        bad, nmax = 0, int(sizes.max())
        obs, exp = np.zeros(nmax), np.zeros(nmax)
        pool = df.groupby("source_id")["response_id"].apply(list).to_dict()
        for sid, order in orders.items():
            p = pool.get(sid, [])
            if sorted(order) != sorted(p):
                bad += 1
                continue
            obs[p.index(order[0])] += 1          # position of the first-tried candidate in the stored pool
            exp[:len(p)] += 1 / len(p)           # uniform ordering: each position equally likely
        keep = exp > 0
        pv = float(chisquare(obs[keep], exp[keep]).pvalue) if obs.sum() >= 25 else None
        out.append({"check": "recorded orders are permutations of the pool", "ok": bad == 0,
                    "detail": f"{bad} of {len(orders)} sources fail"})
        out.append({"check": "uniform ordering (diagnostic chi-square on first positions)",
                    "ok": pv is None or pv > 0.01, "detail": f"p = {pv}" if pv is not None else "too few orders",
                    "note": "a non-rejection does not prove uniformity; draw orders from a seeded RNG"})
    return out
