"""Stage 88 (CPU, seconds): verify Example 1 of paper2 (Thm. 1, optimal stopping with a risk constraint).

Two-attempt toy loop, delivered-risk budget EPS. After the first sample the posterior error probability is one of a
few values; a second sample (price MU) splits it into children. We compute
  * the optimum of programme (P) by linear programming over occupation measures (scipy linprog, HiGHS), with the
    multiplier lambda* of the risk constraint;
  * the same optimum by brute force: every deterministic policy, and every policy that randomises at one history
    between two actions (an LP vertex randomises at most at one history, since (P) has one constraint);
  * the best single bar on the posterior (deliver p < tau, randomise with any fraction at p = tau, otherwise
    continue, abstain after the second sample), randomised and deterministic, by brute force;
  * the best per-attempt bars that equalise risk (delivered risk at each attempt <= EPS), by brute force.
Output: results/example_dp/{summary.json,summary.md}
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

EPS = 0.2
# (weight, posterior after sample 1, [(probability, posterior after sample 2), ...])
EXAMPLE = [
    (0.25, 0.0, [(1.0, 0.0)]),
    (0.25, 0.3, [(0.5, 0.0), (0.5, 0.6)]),
    (0.50, 0.6, [(0.5, 0.45), (0.5, 0.75)]),
]
# The original (withdrawn) example: a randomised single bar ties the optimum there.
OLD_EXAMPLE = [
    (0.5, 0.0, [(1.0, 0.0)]),
    (0.5, 0.5, [(0.5, 0.3), (0.5, 0.7)]),
]
THETAS = np.linspace(0.0, 1.0, 2001)
TOL = 1e-9


def solve_lp(hist, mu):
    """Optimum of (P) and lambda*. Variables per first history: deliver, continue, abstain; per child: deliver,
    abstain (occupation measures)."""
    starts, n = [], 0
    for _, _, children in hist:
        starts.append(n)
        n += 3 + 2 * len(children)
    cost = np.zeros(n)
    risk_row = np.zeros(n)  # Err - EPS * Cov <= 0
    a_eq, b_eq = [], []
    for (w, p, children), b in zip(hist, starts):
        cost[b] -= 1.0
        risk_row[b] += p - EPS
        cost[b + 1] += mu
        row = np.zeros(n)
        row[b:b + 3] = 1.0
        a_eq.append(row)
        b_eq.append(w)
        for j, (q, pc) in enumerate(children):
            k = b + 3 + 2 * j
            cost[k] -= 1.0
            risk_row[k] += pc - EPS
            row = np.zeros(n)
            row[k] = row[k + 1] = 1.0
            row[b + 1] = -q
            a_eq.append(row)
            b_eq.append(0.0)
    res = linprog(cost, A_ub=[risk_row], b_ub=[0.0], A_eq=a_eq, b_eq=b_eq, bounds=[(0, None)] * n, method="highs")
    assert res.status == 0, res.message
    return -res.fun, -res.ineqlin.marginals[0], res.x


def evaluate(hist, first, second):
    """first[i] = (deliver, continue) fractions at first history i (rest abstains); second[i][j] = deliver
    fraction at child j. Returns coverage, errors, expected second samples, and the per-attempt (cov, err)."""
    cov1 = err1 = cov2 = err2 = calls = 0.0
    for i, (w, p, children) in enumerate(hist):
        d, c = first[i]
        cov1 += w * d
        err1 += w * d * p
        calls += w * c
        for j, (q, pc) in enumerate(children):
            m = w * c * q * second[i][j]
            cov2 += m
            err2 += m * pc
    return cov1 + cov2, err1 + err2, calls, (cov1, err1), (cov2, err2)


def objective(hist, mu, first, second):
    cov, err, calls, _, _ = evaluate(hist, first, second)
    if err > EPS * cov + TOL:
        return None
    return cov - mu * calls, cov, err / cov if cov > 0 else 0.0


def brute_optimum(hist, mu):
    """Every deterministic policy, and every policy randomising between two actions at one history. Objective and
    constraint are linear in the mixing weight, so the best weight is 0, 1 or the root of the constraint."""
    first_actions = [(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)]
    nodes = [("first", i) for i in range(len(hist))]
    nodes += [("child", i, j) for i, (_, _, ch) in enumerate(hist) for j in range(len(ch))]
    choices = [first_actions if nd[0] == "first" else [1.0, 0.0] for nd in nodes]

    def split(pol):
        second, k = [], len(hist)
        for _, _, ch in hist:
            second.append(pol[k:k + len(ch)])
            k += len(ch)
        return pol[:len(hist)], second

    def slack(pol):
        cov, err, _, _, _ = evaluate(hist, *split(pol))
        return err - EPS * cov

    best = -np.inf
    for det in itertools.product(*choices):
        val = objective(hist, mu, *split(list(det)))
        if val is not None:
            best = max(best, val[0])
        for r, nd in enumerate(nodes):
            for alt in [a for a in choices[r] if a != det[r]]:
                def mix(th):
                    pol = list(det)
                    if nd[0] == "first":
                        pol[r] = tuple(th * x + (1 - th) * y for x, y in zip(det[r], alt))
                    else:
                        pol[r] = th * det[r] + (1 - th) * alt
                    return pol
                g1, g0 = slack(mix(1.0)), slack(mix(0.0))
                if g1 * g0 < 0:
                    val = objective(hist, mu, *split(mix(g0 / (g0 - g1))))
                    if val is not None:
                        best = max(best, val[0])
    return best


def bar(tau, theta):
    return lambda p: 1.0 if p < tau - TOL else (theta if abs(p - tau) < TOL else 0.0)


def levels(hist):
    vals = {p for _, p, _ in hist} | {pc for _, _, ch in hist for _, pc in ch}
    return sorted(vals) + [1.01]


def bar_policy(hist, rule1, rule2):
    first = [(rule1(p), 1.0 - rule1(p)) for _, p, _ in hist]
    second = [[rule2(pc) for _, pc in ch] for _, _, ch in hist]
    return first, second


def best_single_bar(hist, mu, thetas):
    best = (-np.inf, None)
    for tau in levels(hist):
        for th in thetas:
            first, second = bar_policy(hist, bar(tau, th), bar(tau, th))
            val = objective(hist, mu, first, second)
            if val is not None and val[0] > best[0] + TOL:
                best = (val[0], {"tau": tau, "theta": round(float(th), 4), "coverage": val[1], "risk": val[2]})
    return best


def best_per_attempt(hist, mu, thetas):
    """Per-attempt bars with the risk of each attempt's deliveries at most EPS (CAR's target)."""
    best = (-np.inf, None)
    for t1, t2 in itertools.product(levels(hist), repeat=2):
        for th1 in thetas:
            for th2 in thetas:
                first, second = bar_policy(hist, bar(t1, th1), bar(t2, th2))
                cov, err, calls, (c1, e1), (c2, e2) = evaluate(hist, first, second)
                if e1 > EPS * c1 + TOL or e2 > EPS * c2 + TOL:
                    continue
                val = cov - mu * calls
                if val > best[0] + TOL:
                    best = (val, {"tau1": t1, "theta1": round(float(th1), 4), "tau2": t2,
                                  "theta2": round(float(th2), 4), "coverage": cov})
    return best


def analyse(hist, mu):
    opt, lam, occ = solve_lp(hist, mu)
    brute = brute_optimum(hist, mu)
    assert abs(opt - brute) < 1e-6, (opt, brute)  # exhaustive vertex enumeration agrees with the LP
    single = best_single_bar(hist, mu, THETAS)
    single_det = best_single_bar(hist, mu, [0.0, 1.0])
    per_att = best_per_attempt(hist, mu, np.linspace(0.0, 1.0, 101))
    assert single[0] <= opt + TOL and per_att[0] <= opt + TOL
    return {"mu": mu, "optimum_lp": opt, "optimum_brute": brute, "lambda_star": lam,
            "lp_occupation": [round(float(v), 6) for v in occ],
            "single_bar": single[1] | {"objective": single[0]},
            "single_bar_deterministic": single_det[1] | {"objective": single_det[0]},
            "per_attempt_bars": per_att[1] | {"objective": per_att[0]}}


def main():
    out = Path("results/example_dp")
    out.mkdir(parents=True, exist_ok=True)
    res = {"eps": EPS, "example": EXAMPLE, "old_example": OLD_EXAMPLE,
           "new": [analyse(EXAMPLE, mu) for mu in (0.0, 0.05)],
           "old": [analyse(OLD_EXAMPLE, 0.0)]}
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    lines = ["# Example 1 (Thm. 1) verification, stage 88", "",
             f"Delivered-risk budget eps = {EPS}. Objective = coverage - mu * (expected second samples).", "",
             "| example | mu | optimum (LP) | optimum (brute) | lambda* | best single bar (randomised) | "
             "best deterministic single bar | best per-attempt bars |", "|---|---|---|---|---|---|---|---|"]
    for name in ("new", "old"):
        for r in res[name]:
            s, d, pa = r["single_bar"], r["single_bar_deterministic"], r["per_attempt_bars"]
            lines.append(
                f"| {name} | {r['mu']} | {r['optimum_lp']:.4f} | {r['optimum_brute']:.4f} | {r['lambda_star']:.3f} | "
                f"{s['objective']:.4f} (tau={s['tau']}, theta={s['theta']}, cov={s['coverage']:.4f}) | "
                f"{d['objective']:.4f} (tau={d['tau']}, cov={d['coverage']:.4f}) | "
                f"{pa['objective']:.4f} (tau1={pa['tau1']}, tau2={pa['tau2']}, cov={pa['coverage']:.4f}) |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
