"""Stage 87 (CPU): amendment 9 of results/live_hotpot/PREREGISTRATION.md -- an equally tuned checker-free comparator,
the real adaptive-consistency stopping rule, a log-prob baseline, the hybrid (optimal-stopping) policy, budget
matching by frontier interpolation, and the break-even checker cost with bootstrap intervals.

Rules (same 20 random sample orders per question as stages 81/85; calibration on half the questions, i.i.d.):
  lac@Kmax   learned checker-free loop (registered comparator): logistic P(plurality wrong | share, k, distinct share,
             margin share), fitted on one half of the calibration questions (5 orders each, k = 2..Kmax); one bar,
             fixed-sequence LTT on the loop's delivered answers on the other half (VC-loop's protocol exactly)
  aac@Kmax   Aggarwal et al. (2023) adaptive consistency: Beta(n1 + 1, n2 + 1) stopping statistic
             P(p_2nd >= p_top) = I_0.5(n1 + 1, n2 + 1); one bar by LTT (risk-controlled); aac95@Kmax: their fixed
             bar 0.05 (no risk control, reported for reference)
  ac@Kmax    stage 85's deterministic share loop (1 - share; amendment 8), for continuity
  lp@Kmax    (runs with token log-probs) deliver the current sample when 1 - exp(mean token log-prob) is below one
             bar (LTT, loop level); the only checker-free rule that can stop at k = 1
  vc_loop@K' stage 85's value-conditioned checker loop (K' = 2, 3, 4, 6, 8), refitted on the same draw
  hyb@K      hybrid (registered): at attempt k, deliver the plurality if the learned free posterior q_k (lac's
             logistic, k = 1..K) is below the bar; otherwise call the checker on the new sample and deliver it if
             VC-loop's posterior v_k is below the same bar; else continue; abstain after K. The loop only continues
             after a check, so v_k's features (best earlier risk) always exist. One bar on the posterior (Thm. 1 with
             flat continuation values), fixed-sequence LTT on the other half's delivered answers. Cost = calls +
             rho * checks actually made. Frontier over K = 2, 3, 4, 6, 8.
  dp@K,mu    exploratory: plug-in solution of the Lagrangian programme of Thm. 1 on a discretised state (attempt, bin
             of q, bin of the checked posterior r); family indexed by lambda (most conservative first), LTT as above
Matching (amendment 9, W2): a comparison of X with a checker-free frontier F is made at b = min(budget of X, the
largest budget on F); X's coverage at b is read off X's own frontier (linear interpolation through (0, 0), i.e.
randomising between adjacent budgets; validity then holds at 2 delta by a union bound).
Break-even checker cost rho*_X = (c_F(cov_X) - calls_X) / checks_X, inf (censored at the sample cap) if F never
reaches cov_X. Intervals: question bootstrap (outer) x calibration draws (inner), percentile.
Output: results/hybrid/<run>/{summary.json,summary.md}
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s85", ROOT / "scripts/85_loop_baselines.py")
s85 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s85)
s81, risk, NC = s85.s81, s85.risk, s85.NC
deliver, loop_tau, fit, post = s85.deliver, s81.loop_tau, s81.fit_logistic, s81.post

EPS = 0.2
N_VAL, B_OUT, B_IN = 300, 150, 8
VC_K = (2, 3, 4, 6, 8)
HYB_K, MUS = (2, 3, 4, 6, 8), (0.0, 0.01, 0.03)
LAMS = np.geomspace(2000, 0.5, 80)          # fixed-sequence order: most conservative first
NQ, NR = 20, 10                              # quantile bins of the free / checked posterior


def kmax_set(kv: int) -> list:
    return [k for k in (2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32) if k <= kv]


def load_extra(path: Path, domain: str, kv: int, cache: Path) -> dict:
    """Per order: class ids, correctness and 1 - exp(mean log-prob) of all kv samples (stage 85's orders exactly)."""
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    d = pd.read_json(path, lines=True)
    has_lp = "lp_mean" in d.columns
    CLA, COA, LPA = [], [], []
    for qi, (_, g) in enumerate(d.groupby("problem_id", sort=True)):
        g = g.sort_values("k").head(kv)
        if len(g) < kv:
            continue
        cl = s81.classes(list(g.answer), domain)
        c = g.correct.to_numpy().astype(bool)
        lp = 1 - np.exp(g.lp_mean.astype(float).to_numpy()) if has_lp else np.zeros(kv)
        rng = np.random.default_rng(1000 + qi)
        a, b, e = [], [], []
        for _ in range(NC):
            o = rng.permutation(kv)
            rng.random(kv)
            rng.random(kv)
            a.append(cl[o])
            b.append(c[o])
            e.append(lp[o])
        CLA.append(a)
        COA.append(b)
        LPA.append(e)
    out = {"CLA": np.array(CLA), "COA": np.array(COA), "LPA": np.array(LPA), "has_lp": np.array(has_lp)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def counts(CLA) -> tuple:
    """Per prefix k = 1..kv: free features [share, k, distinct share, margin share] and the top-two counts."""
    Q, NO, kv = CLA.shape
    X = np.zeros((Q, NO, kv, 4))
    N12 = np.zeros((Q, NO, kv, 2))
    for q in range(Q):
        for o in range(NO):
            c = CLA[q, o]
            for k in range(1, kv + 1):
                v = c[:k][c[:k] >= 0]
                if not len(v):
                    X[q, o, k - 1] = [0, k, 1, 0]
                    continue
                n = np.sort(np.unique(v, return_counts=True)[1])[::-1]
                n2 = n[1] if len(n) > 1 else 0
                X[q, o, k - 1] = [n[0] / k, k, len(n) / k, (n[0] - n2) / k]
                N12[q, o, k - 1] = [n[0], n2]
    return X, N12


def frontier_at(points, b) -> float:
    """Coverage of the best randomised mixture of adjacent points of a (cost, coverage) frontier at budget b."""
    p = sorted([(0.0, 0.0)] + list(points))
    c = np.array([x for x, _ in p])
    v = np.maximum.accumulate(np.array([y for _, y in p]))
    return float(np.interp(b, c, v))


def frontier_cost(points, cov) -> float:
    """Fewest budget at which the frontier reaches coverage cov (inf if never: censored at the sample cap)."""
    p = sorted([(0.0, 0.0)] + list(points))
    c = np.array([x for x, _ in p])
    v = np.maximum.accumulate(np.array([y for _, y in p]))
    if cov > v[-1] + 1e-12:
        return float("inf")
    j = int(np.argmax(v >= cov - 1e-12))
    if j == 0:
        return 0.0
    return float(c[j - 1] + (c[j] - c[j - 1]) * (cov - v[j - 1]) / max(v[j] - v[j - 1], 1e-12))


# ---------------------------------------------------------------- hybrid (plug-in dynamic programme)
def hyb_feats(D, q, o, K):
    """Free posterior features (k = 1..K), checked posterior features, plurality wrong, current-sample wrong."""
    X = D["X"][q, o, :K]
    sq = D["SQ"][q, o, :K]
    agree = np.minimum(sq[..., 1:2], 2)
    R = np.concatenate([sq[..., 0:1], X[..., 1:2], agree, X[..., 0:1], sq[..., 0:1] * (agree > 0)], -1)
    return X, R, D["W"][q, o, :K, 1], sq[..., 3]


def edges(v, nb) -> np.ndarray:
    e = np.unique(np.quantile(v, np.linspace(0, 1, nb + 1)[1:-1]))
    return e


class Hybrid:
    """Fitted on half A (posteriors, bins, transition counts); policy(lam) solves the plug-in programme."""

    def __init__(self, D, q, o, K, rho, mu):
        X, R, Wp, Ws = hyb_feats(D, q, o, K)
        self.K, self.rho, self.mu = K, rho, mu
        self.wq = fit(X.reshape(-1, 4), Wp.reshape(-1))
        self.wr = fit(R.reshape(-1, 5), Ws.reshape(-1))
        Pq, Pr = self.post(X, R)
        self.eq = [edges(Pq[..., k], NQ) for k in range(K)]
        self.er = [edges(Pr[..., k], NR) for k in range(K)]
        QB, RB = self.bins(Pq, Pr)
        nq, nr = NQ, NR
        self.qbar = np.zeros((K, nq))
        self.rbar = np.zeros((K, nq, nr))
        self.Pc = np.zeros((K, nq, nr))            # P(r bin | k, q bin)
        self.Pf = np.zeros((K, nq, nq))            # P(q bin at k + 1 | k, q bin)
        self.Pb = np.zeros((K, nq, nr, nq))        # P(q bin at k + 1 | k, q bin, r bin)
        for k in range(K):
            i, j = QB[..., k].ravel(), RB[..., k].ravel()
            pq, pr = Pq[..., k].ravel(), Pr[..., k].ravel()
            for a in range(nq):
                m = i == a
                self.qbar[k, a] = pq[m].mean() if m.any() else (self.qbar[k, a - 1] if a else 0.0)
                self.Pc[k, a] = np.bincount(j[m], minlength=nr) + 1e-3
                self.Pc[k, a] /= self.Pc[k, a].sum()
                for b in range(nr):
                    mb = m & (j == b)
                    self.rbar[k, a, b] = pr[mb].mean() if mb.any() else (pr[m].mean() if m.any() else 1.0)
            if k + 1 < K:
                i2 = QB[..., k + 1].ravel()
                marg = np.bincount(i2, minlength=nq) + 1e-3
                for a in range(nq):
                    m = i == a
                    f = np.bincount(i2[m], minlength=nq) if m.sum() >= 5 else marg
                    self.Pf[k, a] = f / f.sum()
                    for b in range(nr):
                        mb = m & (j == b)
                        g = np.bincount(i2[mb], minlength=nq) if mb.sum() >= 5 else self.Pf[k, a] * f.sum()
                        self.Pb[k, a, b] = g / g.sum()

    def post(self, X, R):
        sh = X.shape[:-1]
        return post(self.wq, X.reshape(-1, 4)).reshape(sh), post(self.wr, R.reshape(-1, 5)).reshape(sh)

    def bins(self, Pq, Pr):
        QB = np.stack([np.searchsorted(self.eq[k], Pq[..., k], side="right") for k in range(self.K)], -1)
        RB = np.stack([np.searchsorted(self.er[k], Pr[..., k], side="right") for k in range(self.K)], -1)
        return QB, RB

    def policy(self, lam, eps):
        """Actions: free state 0 abstain, 1 deliver plurality, 2 check, 3 sample; checked state 0 abstain,
        1 deliver plurality, 4 deliver checked sample, 3 sample. Ties go to the earlier (cheaper) option."""
        K, mu, rho = self.K, self.mu, self.rho
        aA = np.zeros((K, NQ), int)
        aB = np.zeros((K, NQ, NR), int)
        VA_next = None
        for k in range(K - 1, -1, -1):
            dq = 1 - lam * (self.qbar[k] - eps)                       # (NQ,)
            dr = 1 - lam * (self.rbar[k] - eps)                       # (NQ, NR)
            cont_B = (self.Pb[k] @ VA_next - mu) if VA_next is not None else np.full((NQ, NR), -np.inf)
            vB = np.stack([np.zeros((NQ, NR)), np.broadcast_to(dq[:, None], (NQ, NR)), dr, cont_B], -1)
            aB[k] = np.array([0, 1, 4, 3])[np.argmax(vB, -1)]
            VB = vB.max(-1)
            chk = (self.Pc[k] * VB).sum(-1) - mu * rho
            cont_A = (self.Pf[k] @ VA_next - mu) if VA_next is not None else np.full(NQ, -np.inf)
            vA = np.stack([np.zeros(NQ), dq, chk, cont_A], -1)
            aA[k] = np.argmax(vA, -1)
            VA_next = vA.max(-1)
        return aA, aB

    def run(self, QB, RB, Wp, Ws, pol):
        """Simulate a policy on trajectories; returns (delivered, wrong, calls, checks) per trajectory."""
        aA, aB = pol
        sh = QB.shape[:-1]
        live = np.ones(sh, bool)
        acc, wrong = np.zeros(sh, bool), np.zeros(sh, bool)
        calls, checks = np.zeros(sh), np.zeros(sh)
        for k in range(self.K):
            calls = np.where(live, k + 1, calls)
            a = aA[k][QB[..., k]]
            b = np.where(a == 2, aB[k][QB[..., k], RB[..., k]], -1)
            checks += live & (a == 2)
            dq = live & ((a == 1) | (b == 1))
            dr = live & (b == 4)
            acc |= dq | dr
            wrong |= (dq & (Wp[..., k] == 1)) | (dr & (Ws[..., k] == 1))
            live &= ~((a == 0) | (a == 1) | (b == 0) | (b == 1) | (b == 4))
        return acc, wrong, calls, checks


def hyb_rule(D, idx, ch, A, B, pop, K, rho, mu, eps):
    h = Hybrid(D, idx[A][:, None], ch[A], K, rho, mu)
    X0, R0, W0, S0 = hyb_feats(D, idx[B], ch[B, 0], K)
    I0, J0 = h.bins(*h.post(X0, R0))
    lam_ok = None
    for lam in LAMS:                                   # fixed sequence: stop at the first failure
        acc, wr, _, _ = h.run(I0, J0, W0, S0, h.policy(lam, eps))
        if acc.sum() < risk.MIN_PASS:
            continue
        if risk.cp_upper(int(wr[acc].sum()), int(acc.sum()), risk.DELTA) > eps:
            break
        lam_ok = lam
    Xp, Rp, Wpp, Sp = hyb_feats(D, pop[:, None], np.arange(NC)[None, :], K)
    if lam_ok is None:
        return (0.0, 0.0, 0.0, 0.0)                    # nothing certified: abstain without sampling
    acc, wr, calls, checks = h.run(*h.bins(*h.post(Xp, Rp)), Wpp, Sp, h.policy(lam_ok, eps))
    return (wr.sum() / acc.sum() if acc.sum() else 0.0, acc.mean(), float(calls.mean()), float(checks.mean()))


def hyb_run(Sq, Wq, Sv, Wv, tau):
    """Agreement first, checker only when agreement is inconclusive; (delivered, wrong, calls, checks)."""
    free, chk = Sq < tau, Sv < tau
    stop = free | chk
    acc = stop.any(-1)
    a = stop.argmax(-1)
    tk = lambda M: np.take_along_axis(M, a[..., None], -1)[..., 0]  # noqa: E731
    by_free = acc & tk(free)
    wrong = acc & np.where(by_free, tk(Wq) == 1, tk(Wv) == 1)
    calls = np.where(acc, a + 1, Sq.shape[-1])
    return acc, wrong, calls, calls - by_free


def hyb_simple(D, idx, ch, A, B, pop, K, eps):
    SQ, X, W = D["SQ"], D["X"], D["W"]
    qa, oa = idx[A][:, None], ch[A]
    wq = fit(X[qa, oa, :K].reshape(-1, 4), W[qa, oa, :K, 1].reshape(-1))
    tr = SQ[qa, oa, :K]
    wv = fit(s81.vc_feats(tr).reshape(-1, 5), tr[..., 3].reshape(-1))

    def scores(q, o):
        sq = SQ[q, o, :K]
        sh = sq.shape[:-1]
        return (post(wq, X[q, o, :K].reshape(-1, 4)).reshape(sh), W[q, o, :K, 1],
                post(wv, s81.vc_feats(sq).reshape(-1, 5)).reshape(sh), sq[..., 3])
    c0 = scores(idx[B], ch[B, 0])
    b = []
    for t in risk.TAUS:
        acc, wr, _, _ = hyb_run(*c0, t)
        b.append(risk.cp_upper(int(wr.sum()), int(acc.sum()), risk.DELTA) if acc.sum() >= risk.MIN_PASS else np.nan)
    tau = risk.fixed_sequence(b, eps)
    acc, wr, calls, checks = hyb_run(*scores(pop[:, None], np.arange(NC)[None, :]), tau)
    return (wr.sum() / acc.sum() if acc.sum() else 0.0, acc.mean(), float(calls.mean()), float(checks.mean()))


# ---------------------------------------------------------------- one calibration draw
def replicate(D, pop, rng, kv, rho, eps=EPS, full=True) -> dict:
    SQ, W, X, AS, LP = D["SQ"], D["W"], D["X"], D["AS"], D["LPA"]
    n = len(pop) // 2
    idx = pop[rng.integers(0, len(pop), n)]
    ch = rng.integers(0, NC, (n, 5))
    A = np.zeros(n, bool)
    A[rng.permutation(n)[: n // 2]] = True
    B = np.flatnonzero(~A)
    out = {}
    for kk in VC_K:
        if kk <= SQ.shape[2]:
            r, c, ca = s85.vc_rule(SQ, idx, ch, A, B, pop, kk, eps)
            out[f"vc_loop@{kk}"] = (r, c, ca, ca)
    w0, wp = W[idx, ch[:, 0], 1:, 1], W[pop][:, :, 1:, 1]
    ks = kmax_set(kv)
    for km in ks:
        tr = X[idx[A][:, None], ch[A], 1:km].reshape(-1, 4)
        wl = fit(tr, W[idx[A][:, None], ch[A], 1:km, 1].reshape(-1))
        s0 = post(wl, X[idx, ch[:, 0], 1:km].reshape(-1, 4)).reshape(n, km - 1)
        sp = post(wl, X[pop][:, :, 1:km].reshape(-1, 4)).reshape(len(pop), NC, km - 1)
        out[f"lac@{km}"] = deliver(sp, wp[..., : km - 1], loop_tau(s0[B], w0[B, : km - 1], eps), 2, km) + (0.0,)
        for name, a0, ap in (("ac", 1 - X[idx, ch[:, 0], 1:km, 0], 1 - X[pop][:, :, 1:km, 0]),
                             ("aac", AS[idx, ch[:, 0], 1:km], AS[pop][:, :, 1:km])):
            out[f"{name}@{km}"] = deliver(ap, wp[..., : km - 1], loop_tau(a0, w0[:, : km - 1], eps), 2, km) + (0.0,)
        if full:
            out[f"aac95@{km}"] = deliver(AS[pop][:, :, 1:km], wp[..., : km - 1], 0.05, 2, km) + (0.0,)
        if D["has_lp"]:
            out[f"lp@{km}"] = deliver(LP[pop][:, :, :km], ~D["COA"][pop][:, :, :km],
                                      loop_tau(LP[idx, ch[:, 0], :km], ~D["COA"][idx, ch[:, 0], :km], eps), 1, km) + (0.0,)
    for K in HYB_K:
        if K <= SQ.shape[2]:
            out[f"hyb@{K}"] = hyb_simple(D, idx, ch, A, B, pop, K, eps)
    for mu in (MUS if full else ()):                  # exploratory: validity draws only (slow)
        out[f"dp@4,{mu}"] = hyb_rule(D, idx, ch, A, B, pop, 4, rho, mu, eps)
    return out


# ---------------------------------------------------------------- frontiers and matched comparisons
def fronts(cell, rho, kv) -> dict:
    """(cost, coverage) points per family; cost in generator calls ('calls') or FLOPs ('flops')."""
    fam = {"lac": [f"lac@{k}" for k in kmax_set(kv)], "ac": [f"ac@{k}" for k in kmax_set(kv)],
           "aac": [f"aac@{k}" for k in kmax_set(kv)], "lp": [f"lp@{k}" for k in kmax_set(kv)],
           "vc": [r for r in cell if r.startswith("vc_loop@")], "hyb": [r for r in cell if r.startswith("hyb@")],
           "dp": [r for r in cell if r.startswith("dp@")]}
    out = {}
    for f, rs in fam.items():
        rs = [r for r in rs if r in cell]
        out[f] = {"calls": [(cell[r][2], cell[r][1]) for r in rs],
                  "flops": [(cell[r][2] + rho * cell[r][3], cell[r][1]) for r in rs]}
    return out


ANCHOR = {"vc": "vc_loop@4", "hyb": "hyb@4", "dp": "dp@4,0.01"}
PAIRS = (("vc", "lac", "calls"), ("vc", "lac", "flops"), ("hyb", "lac", "calls"), ("hyb", "lac", "flops"),
         ("hyb", "vc", "calls"), ("hyb", "vc", "flops"), ("lac", "ac", "calls"), ("aac", "lac", "calls"),
         ("vc", "ac", "flops"), ("lp", "lac", "calls"))


def matched_gain(cell, F, x, y, unit, rho):
    """Coverage of x minus y at b = min(x's anchor budget (or its largest), y's largest budget)."""
    if not F[x][unit] or not F[y][unit]:
        return np.nan, np.nan
    a = ANCHOR.get(x)
    bx = (cell[a][2] + (rho * cell[a][3] if unit == "flops" else 0)) if a else max(c for c, _ in F[x][unit])
    b = min(bx, max(c for c, _ in F[y][unit]))
    return frontier_at(F[x][unit], b) - frontier_at(F[y][unit], b), b


def break_even(cell, F, x, rho_unused=None):
    """rho*_x = (c_lac(cov_x) - calls_x) / checks_x against the learned checker-free frontier."""
    a = cell[ANCHOR[x]]
    return (frontier_cost(F["lac"]["calls"], a[1]) - a[2]) / max(a[3], 1e-9)


def summarise(reps):
    keys = reps[0].keys()
    return {r: tuple(np.mean([o[r][i] for o in reps]) for i in range(4)) for r in keys}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--checker", default="prm")
    ap.add_argument("--domain", default="math", choices=("math", "qa"))
    ap.add_argument("--rho", type=float, required=True)
    ap.add_argument("--kv", type=int, default=8)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    assert frontier_at([(2, .5)], 1) == .25 and frontier_cost([(2, .5)], .25) == 1.0
    assert frontier_cost([(2, .5)], .6) == float("inf")
    nv, bo, bi = (N_VAL // 10, B_OUT // 10, B_IN // 2) if args.quick else (N_VAL, B_OUT, B_IN)
    out = Path(args.out)
    cache = ROOT / "data/external/cache85"
    D = s85.load(Path(args.samples), args.checker, args.domain, args.kv, cache / (out.name + "_a8.npz"))
    D.update(load_extra(Path(args.samples), args.domain, args.kv, cache / (out.name + "_a9.npz")))
    D["has_lp"] = bool(D["has_lp"])
    D["X"], N12 = counts(D["CLA"])
    assert np.allclose(D["X"][..., 0], D["F"][..., 0]), "class ids do not reproduce stage 85's orders"
    D["AS"] = beta_dist.cdf(0.5, N12[..., 0] + 1, N12[..., 1] + 1)
    Q = len(D["F"])
    rng = np.random.default_rng(87)
    allq = np.arange(Q)
    val = [replicate(D, allq, rng, args.kv, args.rho) for _ in range(nv)]
    cell = {}
    for r in val[0]:
        v = np.array([o[r] for o in val])
        cell[r] = {"p_violation": float(np.mean(v[:, 0] > EPS)), "risk_mean": float(v[:, 0].mean()),
                   "risk_max": float(v[:, 0].max()), "coverage": float(v[:, 1].mean()), "calls": float(v[:, 2].mean()),
                   "checks": float(v[:, 3].mean())}
    mean = {r: (c["risk_mean"], c["coverage"], c["calls"], c["checks"]) for r, c in cell.items()}
    F = fronts(mean, args.rho, args.kv)
    point = {f"{x}-{y}({u})": matched_gain(mean, F, x, y, u, args.rho) for x, y, u in PAIRS}
    be_point = {x: break_even(mean, F, x) for x in ("vc", "hyb")}
    boot, be_boot = {p: [] for p in point}, {x: [] for x in be_point}
    for _ in range(bo):
        pop = rng.integers(0, Q, Q)
        m = summarise([replicate(D, pop, rng, args.kv, args.rho, full=False) for _ in range(bi)])
        Fb = fronts(m, args.rho, args.kv)
        for x, y, u in PAIRS:
            boot[f"{x}-{y}({u})"].append(matched_gain(m, Fb, x, y, u, args.rho)[0])
        for x in be_boot:
            be_boot[x].append(break_even(m, Fb, x))
    gains = {p: {"gain": float(point[p][0]), "budget": float(point[p][1]),
                 "ci95": [float(np.nanquantile(boot[p], .025)), float(np.nanquantile(boot[p], .975))]} for p in point}
    qi = lambda v, q: float(np.quantile(v, q, method="inverted_cdf"))  # noqa: E731  (no interpolation into inf)
    be = {x: {"rho_star": float(be_point[x]), "ci95": [qi(be_boot[x], .025), qi(be_boot[x], .975)],
              "median": qi(be_boot[x], .5), "censored": float(np.mean(np.isinf(be_boot[x])))} for x in be_point}
    res = {"n_questions": Q, "kv": args.kv, "rho": args.rho, "eps": EPS, "has_lp": D["has_lp"],
           "accuracy": float(1 - D["W"][:, :, 0, 0].mean()), "rules": cell, "gains": gains, "break_even": be,
           "replicates": {"validity": nv, "outer": bo, "inner": bi}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = [f"questions {Q}, accuracy {res['accuracy']:.3f}, rho {args.rho}, KV {args.kv}, eps {EPS}", "",
          "| rule | P(risk>eps) | mean risk | max risk | coverage | calls | checks | FLOPs (calls) |", "|---|---|---|---|---|---|---|---|"]
    for r, v in cell.items():
        md.append(f"| {r} | {v['p_violation']:.3f} | {v['risk_mean']:.3f} | {v['risk_max']:.3f} | {v['coverage']:.3f} | "
                  f"{v['calls']:.2f} | {v['checks']:.2f} | {v['calls'] + args.rho * v['checks']:.2f} |")
    md += ["", "| comparison (frontier interpolation at the lower budget) | budget | gain | 95% CI |", "|---|---|---|---|"]
    for p, g in gains.items():
        md.append(f"| {p} | {g['budget']:.2f} | {g['gain']:+.3f} | [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}] |")
    md += ["", "| rule | rho* vs learned AC | bootstrap median | 95% CI | share censored (inf) |", "|---|---|---|---|---|"]
    for x, v in be.items():
        md.append(f"| {ANCHOR[x]} | {v['rho_star']:+.2f} | {v['median']:+.2f} | [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] | "
                  f"{v['censored']:.2f} |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
