"""Stage 85 (CPU, ~10-30 min per run): loop-level rules against checker-free baselines (amendment 7 of
results/live_hotpot/PREREGISTRATION.md).

Rules, all on the same random sample orders as stage 81 (NC = 20 orders per question):
  single      one bar on first attempts (LTT), used at every attempt                 [checker]
  loop        one bar on the raw checker risk, LTT on the loop's delivered answers    [checker]
  vc_loop     the same on the value-conditioned posterior (logistic fitted on half)   [checker]
  ac@Kmax     checker-free adaptive consistency: from k = 2, stop when the vote score 1 - share (deterministic,
              amendment 8) is below one bar; deliver the plurality answer; abstain after Kmax samples; LTT on
              the loop's delivered answers (Prop. 3 exactly; no checker)
  ac_rt@Kmax  ablation: the same with the randomised score 1 - share + U / k of amendment 7 (superseded)
  loop@K', vc_loop@K'  frontiers over attempt budgets K' (amendment 8; validity draws only)
  clm         Quach et al. (conformal language modeling): output set, quality >= lambda_q enters (deduplicated by
              answer equivalence), stop when best quality >= lambda_s; Bonferroni LTT on the miss rate over a 10 x 10
              grid; smallest-set valid configuration. Reported: miss rate, set size, singleton share, calls.
Grid tau in {0.005, ..., 0.995}; delta 0.1; MIN_PASS 20.

Validity: N_VAL calibration draws (half the questions, i.i.d.) on the fixed population; exact delivered risk;
P(risk > eps), P(risk > eps + 0.02), mean, p90, max.
Expected paired gain E[cov_A - cov_B] (both calibrated on the same draw): B_OUT question resamples x B_IN draws,
inner mean, percentile interval. Matched budgets: ac@Kmax with the smallest Kmax whose mean calls >= vc_loop's mean
calls (matched calls) or >= vc_loop's mean calls x (1 + rho) (matched FLOPs; rho from stage 82).

Break-even checker cost (amendment 8): rho* = c_AC(cov_vc) / calls_vc - 1, c_AC the fewest mean calls at which the
AC frontier (linear interpolation from (0, 0) through ac@2..ac@KV) reaches vc_loop's coverage.

Output: results/loop_baselines/<run>/{summary.json,summary.md}
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s81", ROOT / "scripts/81_certified_consistency.py")
s81 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s81)
risk = s81.risk
risk.TAUS = np.round(np.linspace(0.005, 0.995, 199), 3)          # finer grid (amendment 7)
risk.cp_upper = lru_cache(maxsize=None)(risk.cp_upper)           # same (k, n, delta) recur across replicates

K, NC, EPS, DELTA = 4, 20, (0.1, 0.15, 0.2, 0.3), risk.DELTA
N_VAL, B_OUT, B_IN = 500, 200, 20
LAM = np.round(np.arange(0, 1, 0.1), 1)
FRONT = (2, 3, 6, 8)                     # extra attempt budgets for loop / vc_loop (K = 4 is the registered one)


def load(path: Path, col: str, domain: str, kv: int, cache: Path) -> dict:
    """Stage 81's features (same orders and seeds) plus per-order classes, qualities and labels for CLM."""
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    d = pd.read_json(path, lines=True)
    F, W, SQ, CL, QU, CO = [], [], [], [], [], []
    for qi, (_, g) in enumerate(d.groupby("problem_id", sort=True)):
        g = g.sort_values("k").head(kv)
        if len(g) < kv:
            continue
        s = 1 - g[col].astype(float).fillna(0.0).to_numpy()
        c = g.correct.to_numpy().astype(bool)
        cl = s81.classes(list(g.answer), domain)
        rng = np.random.default_rng(1000 + qi)
        fq, wq, sq, clq, quq, coq = [], [], [], [], [], []
        for _ in range(NC):
            o = rng.permutation(kv)
            key, u = rng.random(kv), rng.random(kv)
            ff, ww = zip(*(s81.prefix(cl[o], s[o], c[o], key, u[k - 1], k) for k in range(1, kv + 1)))
            fq.append(ff)
            wq.append(ww)
            sq.append(s81.sequential(cl[o], s[o], c[o], min(kv, max(FRONT))))
            clq.append(cl[o][:K])
            quq.append(1 - s[o][:K])
            coq.append(c[o][:K])
        for a, b in ((F, fq), (W, wq), (SQ, sq), (CL, clq), (QU, quq), (CO, coq)):
            a.append(b)
    out = {"F": np.array(F), "W": np.array(W), "SQ": np.array(SQ), "CL": np.array(CL), "QU": np.array(QU),
           "CO": np.array(CO)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def clm_table(CL, QU, CO) -> tuple:
    """(miss, size, calls), each (n_config, Q, NC), for every (lambda_q, lambda_s) on the grid."""
    miss, size, calls = [], [], []
    for lq in LAM:
        for ls in LAM:
            inc = np.zeros(CL.shape, bool)
            stop = np.full(CL.shape[:2], K)
            best = np.full(CL.shape[:2], -1.0)
            for j in range(K):
                live = stop == K
                dup = ((CL[..., :j] == CL[..., j:j + 1]) & inc[..., :j]).any(-1)
                inc[..., j] = live & (QU[..., j] >= lq) & (CL[..., j] >= 0) & ~dup
                best = np.where(inc[..., j], np.maximum(best, QU[..., j]), best)
                stop = np.where(live & (best >= ls), j + 1, stop)
            miss.append(~(inc & CO).any(-1))
            size.append(inc.sum(-1))
            calls.append(stop)
    return np.array(miss), np.array(size), np.array(calls)


def clm_pick(miss_cal, size_cal, eps) -> int:
    n = miss_cal.shape[1]
    ok = [risk.cp_upper(int(m.sum()), n, DELTA / len(miss_cal)) <= eps for m in miss_cal]
    ok = np.flatnonzero(ok)
    return int(ok[np.argmin(size_cal[ok].mean(1))]) if len(ok) else -1


def deliver(S, H, tau, first_k=1, kmax=None) -> tuple:
    """Exact (risk, coverage, calls) of a one-bar loop; S, H: (..., attempts); attempt j costs first_k + j calls."""
    ok = S < tau
    acc = ok.any(-1)
    a = ok.argmax(-1)
    wrong = acc & (np.take_along_axis(H, a[..., None], -1)[..., 0] == 1)
    calls = np.where(acc, a + first_k, S.shape[-1] + first_k - 1 if kmax is None else kmax)
    return (wrong.sum() / acc.sum() if acc.sum() else 0.0, acc.mean(), float(calls.mean()))


def ac_frontier_calls(cell, cov, kv) -> float:
    """Fewest mean calls at which the AC frontier reaches coverage cov (inf if never)."""
    c, v = [0.0], [0.0]
    for k in range(2, kv + 1):
        x = cell[f"ac@{k}"]
        if x["coverage"] > v[-1]:
            c.append(x["calls"])
            v.append(x["coverage"])
    return float(np.interp(cov, v, c)) if cov <= v[-1] else float("inf")


def vc_rule(SQ, idx, ch, A, B, pop, kk, eps) -> tuple:
    """Value-conditioned loop with kk attempts (logistic on the A half, one bar by LTT on the B half)."""
    tr = SQ[idx[A][:, None], ch[A], :kk]
    c0 = SQ[idx, ch[:, 0], :kk]
    wv = s81.fit_logistic(s81.vc_feats(tr).reshape(-1, 5), tr[..., 3].reshape(-1))
    V0 = s81.post(wv, s81.vc_feats(c0).reshape(-1, 5)).reshape(len(idx), kk)
    Vp = s81.post(wv, s81.vc_feats(SQ[pop][:, :, :kk]).reshape(-1, 5)).reshape(len(pop), NC, kk)
    return deliver(Vp, SQ[pop][:, :, :kk, 3], s81.loop_tau(V0[B], c0[B, :, 3], eps))


def replicate(D, pop, eps, rng, kv, CLMT, frontier=False) -> dict:
    F, W, SQ = D["F"], D["W"], D["SQ"]
    n = len(pop) // 2
    idx = pop[rng.integers(0, len(pop), n)]
    ch = rng.integers(0, NC, (n, 5))
    A = np.zeros(n, bool)
    A[rng.permutation(n)[: n // 2]] = True
    B = np.flatnonzero(~A)
    c0 = SQ[idx, ch[:, 0], :K]
    S0, H0 = c0[..., 0], c0[..., 3]
    Sp, Hp = SQ[pop][:, :, :K, 0], SQ[pop][:, :, :K, 3]
    out = {"single": deliver(Sp, Hp, s81.ltt(S0[:, 0], H0[:, 0], eps)),
           "loop": deliver(Sp, Hp, s81.loop_tau(S0, H0, eps)),
           "vc_loop": vc_rule(SQ, idx, ch, A, B, pop, K, eps)}
    for kk in (FRONT if frontier else ()):
        if kk <= SQ.shape[2]:
            c1 = SQ[idx, ch[:, 0], :kk]
            out[f"loop@{kk}"] = deliver(SQ[pop][:, :, :kk, 0], SQ[pop][:, :, :kk, 3], s81.loop_tau(c1[..., 0], c1[..., 3], eps))
            out[f"vc_loop@{kk}"] = vc_rule(SQ, idx, ch, A, B, pop, kk, eps)
    w0, wp = W[idx, ch[:, 0], 1:, 1], W[pop][:, :, 1:, 1]           # k = 2..kv; random-tie plurality wrong
    for name, a0, ap, top in (("ac", 1 - F[idx, ch[:, 0], 1:, 0], 1 - F[pop][:, :, 1:, 0], kv),
                              ("ac_rt", F[idx, ch[:, 0], 1:, 5], F[pop][:, :, 1:, 5], min(kv, 8) if frontier else 1)):
        for km in range(2, top + 1):
            out[f"{name}@{km}"] = deliver(ap[..., : km - 1], wp[..., : km - 1],
                                          s81.loop_tau(a0[:, : km - 1], w0[:, : km - 1], eps), first_k=2, kmax=km)
    miss, size, calls = CLMT
    j = clm_pick(miss[:, idx, ch[:, 0]], size[:, idx, ch[:, 0]], eps)
    # no valid configuration = CLM certifies nothing at this eps (recorded as NaN, counted in `certified`)
    out["clm"] = ((miss[j][pop].mean(), size[j][pop].mean(), float(calls[j][pop].mean()),
                   float((size[j][pop] == 1).mean())) if j >= 0 else (np.nan,) * 4)
    return out


def matched(cell, target, kv) -> str:
    ks = [k for k in range(2, kv + 1) if cell[f"ac@{k}"]["calls"] >= target - 1e-9]
    return f"ac@{ks[0] if ks else kv}"


def pct(x, q) -> float:
    return float(np.quantile(x, q))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--checker", default="prm")
    ap.add_argument("--domain", default="math", choices=("math", "qa"))
    ap.add_argument("--rho", type=float, required=True, help="stage-82 FLOPs ratio (checker call / generator call)")
    ap.add_argument("--kv", type=int, default=8)
    ap.add_argument("--eps", type=float, nargs="*", default=EPS)
    ap.add_argument("--quick", action="store_true", help="10x fewer replicates (smoke test)")
    args = ap.parse_args()
    assert deliver(np.array([[.9, .1]]), np.array([[0, 1]]), .5) == (1.0, 1.0, 2.0)
    assert ac_frontier_calls({"ac@2": {"coverage": .5, "calls": 2.0}}, .25, 2) == 1.0
    nv, bo, bi = (N_VAL // 10, B_OUT // 10, B_IN // 4) if args.quick else (N_VAL, B_OUT, B_IN)
    out = Path(args.out)
    D = load(Path(args.samples), args.checker, args.domain, args.kv,
             ROOT / "data/external/cache85" / (out.name + "_a8.npz"))
    Q = len(D["F"])
    CLMT = clm_table(D["CL"], D["QU"], D["CO"])
    rng = np.random.default_rng(85)
    allq = np.arange(Q)
    res = {"n_questions": Q, "kv": args.kv, "rho": args.rho, "accuracy": float(1 - D["W"][:, :, 0, 0].mean()),
           "pass@K": float(1 - (~D["CO"]).all(-1).mean()), "eps": {}}
    for eps in args.eps:
        val = [replicate(D, allq, eps, rng, args.kv, CLMT, frontier=eps == 0.2) for _ in range(nv)]
        cell = {}
        for r in val[0]:
            v = np.array([o[r] for o in val])
            if r == "clm":
                cert = float(np.isfinite(v[:, 0]).mean())
                v = v[np.isfinite(v[:, 0])] if cert else np.zeros((1, 4))
            cell[r] = {"p_violation": float(np.mean(v[:, 0] > eps)), "p_violation_02": float(np.mean(v[:, 0] > eps + .02)),
                       "risk_mean": float(v[:, 0].mean()), "risk_p90": pct(v[:, 0], .9), "risk_max": float(v[:, 0].max()),
                       "coverage": float(v[:, 1].mean()), "calls": float(v[:, 2].mean())}
            if r == "clm":
                cell[r].update(set_size=cell[r].pop("coverage"), singleton=float(v[:, 3].mean()), certified=cert)
        mc = matched(cell, cell["vc_loop"]["calls"], args.kv)
        mf = matched(cell, cell["vc_loop"]["calls"] * (1 + args.rho), args.kv)
        ml = matched(cell, cell["loop"]["calls"] * (1 + args.rho), args.kv)
        pairs = {"vc_loop-ac(calls)": ("vc_loop", mc), "vc_loop-ac(flops)": ("vc_loop", mf),
                 "vc_loop-ac@4": ("vc_loop", "ac@4"), "loop-ac(flops)": ("loop", ml), "vc_loop-loop": ("vc_loop", "loop"),
                 "loop-single": ("loop", "single")}
        # expected paired gain: outer question bootstrap, inner mean over calibration draws
        outer = {p: [] for p in pairs}
        single_draw = {p: [] for p in pairs}
        for _ in range(bo):
            pop = rng.integers(0, Q, Q)
            reps = [replicate(D, pop, eps, rng, args.kv, CLMT) for _ in range(bi)]
            for p, (a, b) in pairs.items():
                d = [o[a][1] - o[b][1] for o in reps]
                outer[p].append(np.mean(d))
                single_draw[p] += d
        gains = {p: {"pair": list(pairs[p]), "expected_gain": float(np.mean(outer[p])),
                     "ci95": [pct(outer[p], .025), pct(outer[p], .975)],
                     "single_draw_95": [pct(single_draw[p], .025), pct(single_draw[p], .975)]} for p in pairs}
        be = {r: ac_frontier_calls(cell, cell[r]["coverage"], args.kv) / cell[r]["calls"] - 1
              for r in cell if r.startswith(("loop", "vc_loop"))}
        res["eps"][str(eps)] = {"rules": cell, "gains": gains, "matched": {"calls": mc, "flops": mf, "loop_flops": ml},
                                "break_even_rho": be}
        print(f"eps {eps} done", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = [f"questions {Q}, accuracy {res['accuracy']:.3f}, pass@{K} {res['pass@K']:.3f}, rho {args.rho}, KV {args.kv}", "",
          "| eps | rule | P(risk>eps) | P(risk>eps+.02) | mean risk | p90 | max | coverage | calls |",
          "|---|---|---|---|---|---|---|---|---|"]
    for eps, x in res["eps"].items():
        for r, v in x["rules"].items():
            cov = (f"set {v['set_size']:.2f}, singleton {v['singleton']:.2f}, certified {v['certified']:.2f}" if r == "clm"
                   else f"{v['coverage']:.3f}")
            md.append(f"| {eps} | {r} | {v['p_violation']:.3f} | {v['p_violation_02']:.3f} | {v['risk_mean']:.3f} | "
                      f"{v['risk_p90']:.3f} | {v['risk_max']:.3f} | {cov} | {v['calls']:.2f} |")
    md += ["", "| eps | comparison | rules | expected gain | 95% CI (expected) | 95% single-draw range |", "|---|---|---|---|---|---|"]
    for eps, x in res["eps"].items():
        for p, g in x["gains"].items():
            md.append(f"| {eps} | {p} | {' - '.join(g['pair'])} | {g['expected_gain']:+.3f} | "
                      f"[{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}] | [{g['single_draw_95'][0]:+.3f}, {g['single_draw_95'][1]:+.3f}] |")
    md += ["", f"| eps | rule | break-even checker cost rho* (generator calls; FLOPs rho = {args.rho}) |", "|---|---|---|"]
    for eps, x in res["eps"].items():
        md += [f"| {eps} | {r} | {v:+.2f} |" for r, v in x["break_even_rho"].items()]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
