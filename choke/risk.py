"""Statistics behind the guarantee: one loop-level threshold for a retry chain (calibrated on what the chain
delivers; what the proxy ships), per-attempt thresholds (CAR; kept for comparison) and a label-free first-attempt
threshold for a generator the calibration never saw (law-based shift adaptation)."""
from __future__ import annotations

import numpy as np
from scipy.stats import beta as beta_dist

TAUS = np.round(np.linspace(0.02, 0.98, 49), 2)
MIN_PASS = 20          # a threshold whose evidence covers fewer questions is skipped, not tested
DELTA = 0.1


def cp_upper(k: int, n: int, delta: float = DELTA) -> float:
    """One-sided (1 - delta) Clopper-Pearson upper bound for a binomial proportion."""
    return 1.0 if k >= n else float(beta_dist.ppf(1 - delta, k + 1, n - k))


def fixed_sequence(bounds, eps: float) -> float:
    """Largest tau reached, strict -> lenient, before the first bound exceeds eps. 0 = always abstain."""
    chosen = 0.0
    for tau, b in zip(TAUS, bounds):
        if np.isnan(b):
            continue
        if b > eps:
            break
        chosen = float(tau)
    return chosen


def deliver(S, H, taus) -> tuple:
    """(accepted, wrong, calls) per chain. S, H: (chains, attempts) verifier scores and error labels."""
    ok = S < np.asarray(taus)[None, :]
    acc = ok.any(1)
    a = ok.argmax(1)
    return acc, acc & (H[np.arange(len(H)), a] == 1), np.where(acc, a + 1, S.shape[1])


def bound(w, h, mask, delta) -> float:
    """CP upper bound on the weighted P(wrong | mask), with n = distinct questions in the mask: the chains
    of one question are correlated (retry inflation), so a question is the unit of evidence.
    w: (2, chains) array, row 0 weights (each question sums to 1), row 1 question index."""
    wt, q = w
    n = len(np.unique(q[mask]))
    if n < MIN_PASS:
        return np.nan
    # shortcut: distinct questions as n ignores within-question weighting; a cluster bootstrap is exact
    return cp_upper(int(np.ceil(n * (wt * h)[mask].sum() / wt[mask].sum())), n, delta)


def loop_threshold(S, H, w, eps: float, delta: float = DELTA) -> list:
    """Loop-level bar: one tau for every attempt, chosen by fixed-sequence testing on the chain's delivered
    answers (the first attempt with S < tau), so the delivered rate itself is what is bounded. Returned as a
    per-attempt list (all equal) to keep the Guard API."""
    b = []
    for t in TAUS:
        acc, h, _ = deliver(S, H, [t] * S.shape[1])
        b.append(bound(w, h, acc, delta))
    return [fixed_sequence(b, eps)] * S.shape[1]


def per_attempt_thresholds(S, H, w, eps: float, delta: float = DELTA, tau0: float | None = None) -> list:
    """CAR: tau_k for every attempt so that P(wrong | accepted at k, earlier attempts rejected) <= eps,
    each at delta / K. The delivered rate is a mixture of these, so it is <= eps for any chain length.
    tau0 pins the first attempt (e.g. from `law_threshold` for a new generator)."""
    K = S.shape[1]
    taus, reach = [], np.ones(len(S), bool)
    for k in range(K):
        if k == 0 and tau0 is not None:
            t = tau0
        else:
            t = fixed_sequence([bound(w, H[:, k] == 1, reach & (S[:, k] < c), delta / K) for c in TAUS], eps)
        taus.append(t)
        reach &= S[:, k] >= t
    return taus


def law_curve(s_src, h_src, s_tgt) -> tuple:
    """P(wrong | pass) per tau for a target generator from its UNLABELLED scores: the verifier's error rates
    from labelled data, the target's error rate from its flag rate (black-box shift estimation), Bayes."""
    flag = s_src[None, :] >= TAUS[:, None]
    alpha = flag[:, h_src == 0].mean(1)
    beta_ = 1 - flag[:, h_src == 1].mean(1)
    q_t = (s_tgt[None, :] >= TAUS[:, None]).mean(1)
    j = int(np.argmax(1 - alpha - beta_))
    h_t = float(np.clip((q_t[j] - alpha[j]) / max(1 - alpha[j] - beta_[j], 1e-6), 0, 1))
    num = h_t * beta_
    return num / np.maximum(num + (1 - h_t) * (1 - alpha), 1e-12), h_t


def law_threshold(s_src, h_src, s_tgt, eps: float, rng, delta: float = DELTA, n_boot: int = 300) -> float:
    """First-attempt threshold for a new generator, no labels from it: bootstrap upper bound of law_curve."""
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(s_src), len(s_src))
        t = rng.integers(0, len(s_tgt), len(s_tgt))
        boots.append(law_curve(s_src[i], h_src[i], s_tgt[t])[0])
    upper = np.quantile(np.array(boots), 1 - delta, axis=0)
    upper[(s_tgt[None, :] < TAUS[:, None]).sum(1) < MIN_PASS] = np.nan
    return fixed_sequence(upper, eps)
