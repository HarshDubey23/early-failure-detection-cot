"""Stage 84 (CPU, seconds): evaluate H5-H8, H10-H12 and H15 (amendments 3, 5, 6) on the stage 81 summaries of the
confirmatory runs R1-R4 and G2-G4 (Qwen PRM; round 6), and the same quantities on the earlier (exploratory) runs for reference. H9 is stage 83.
H12 was registered for PRM-checked MATH-500 runs only (R1 and R4 here); on the other runs it is exploratory.
H16-H18 (amendment 7) are read from the stage 85 summaries; on every run analysed here they are exploratory
(confirmatory only on G2-G4).
Output: results/certified_consistency/hypotheses.{json,md}"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "results/certified_consistency"
CONF = ["r1_math_qwen7b_prm", "r1_math_qwen7b_judge", "r2_gsm8k_qwen15_prm", "r2_gsm8k_qwen15_judge",
        "r3_gsm8k_qwenmath15_prm", "r3_gsm8k_qwenmath15_judge", "r4_math_dsmath7b_prm"]
EXPL = ["math_qwen15_prm", "math_judge_qwen15", "math_phi35", "hotpot_qwen7b", "hotpot_phi35"]
H7_RULES = ("vote", "wvote", "check", "combo")
CONF_G = ["g2_qwen15_qprm", "g2_phi35_qprm", "g3_qwen15_qprm", "g3_qwen7b_qprm", "g4_qwen7b_qprm"]   # amendment 5
H12_SCOPE = {"r1_math_qwen7b_prm", "r4_math_dsmath7b_prm", *CONF_G[:4],   # G4 is OlympiadBench, not MATH-500
             *(f"{r}_{c}" for r in ("s2_qwen14b", "s3_llama8b", "s4_mistral7b") for c in ("qprm", "sky"))}
L = ROOT / "results/loop_baselines"
QA_CQ = min(json.loads((C / r / "summary.json").read_text())["c_q"] for r in ("hotpot_qwen7b", "hotpot_phi35"))


def evaluate(run: str) -> dict:
    s = json.loads((C / run / "summary.json").read_text())
    e = s["eps"]["0.2"]
    g, r = e["gains"], e["rules"]
    h7 = max((v["p_violation"], f"{eps}/{k}") for eps, x in s["eps"].items() for k, v in x["rules"].items()
             if v["coverage"] > 0.01 and (k == "adaptive" or (k.split("@")[0] in H7_RULES and int(k.split("@")[1]) <= 4)))
    kc = next(k for k in g if k.startswith("wvote@3-vote@") and k.endswith("(cost)"))
    kc2 = next(k for k in g if k.startswith("combo@3-vote@") and k.endswith("(cost)"))
    return {"accuracy": s["accuracy"], "c_q": s["c_q"], "mv_timeouts": s["math_verify"]["timeouts"],
            "mv_calls": s["math_verify"]["calls"],
            "H5 combo@3-wvote@3": g["combo@3-wvote@3"], "H5": g["combo@3-wvote@3"][1] > 0,
            "H6 wvote@3-vote@3": g["wvote@3-vote@3"], "H6": g["wvote@3-vote@3"][1] > 0,
            "H7 max P(risk>eps)": h7, "H7": h7[0] <= 0.10,
            "H8 " + kc: g[kc], "H8 " + kc2: g[kc2],
            "H10": s["c_q"] < QA_CQ,
            "H11 wvotek@3-vote@3": g["wvotek@3-vote@3"], "H11": g["wvotek@3-vote@3"][1] > 0,  # amendment 8
            "H12 P(viol) single/car/vc": [r[k]["p_violation"] for k in ("single", "car", "vc")],
            "H12": r["single"]["p_violation"] > 0.10 and max(r["car"]["p_violation"], r["vc"]["p_violation"]) <= 0.10,
            "H15 P(viol) loop/vc_loop": [r[k]["p_violation"] for k in ("loop", "vc_loop")],
            "H15 loop-car": g["loop-car"],
            "H15": max(r["loop"]["p_violation"], r["vc_loop"]["p_violation"]) <= 0.10 and g["loop-car"][1] > 0,
            "coverage@0.2": {k: round(r[k]["coverage"], 3) for k in ("vote@3", "vote_rt@3", "wvote@3", "wvotek@3",
                             "combo@3", "vote@8", "vote_rt@8", "single", "loop", "car", "vc", "vc_loop")},
            "combo@3-wvotek@3": g["combo@3-wvotek@3"], "H12 registered scope": run in H12_SCOPE, **loop85(run)}


def loop85(run: str) -> dict:
    p = L / run / "summary.json"
    if not p.exists():
        return {}
    e = json.loads(p.read_text())["eps"]["0.2"]
    g, r, m = e["gains"], e["rules"], e["matched"]
    return {"H16 vc_loop-ac(calls)": [g["vc_loop-ac(calls)"]["expected_gain"], *g["vc_loop-ac(calls)"]["ci95"]],
            "H16": g["vc_loop-ac(calls)"]["ci95"][0] > 0,
            "H17 vc_loop-ac(flops)": [g["vc_loop-ac(flops)"]["expected_gain"], *g["vc_loop-ac(flops)"]["ci95"]],
            "H17": g["vc_loop-ac(flops)"]["ci95"][0] > 0, "matched": m,
            "H18 P(viol)": [r[m["calls"]]["p_violation"], r[m["flops"]]["p_violation"]],
            "H18": max(r[m["calls"]]["p_violation"], r[m["flops"]]["p_violation"]) <= 0.10}


G_PAIRS = ["g2_qwen15_qprm", "g2_phi35_qprm", "g3_qwen15_qprm", "g3_qwen7b_qprm", "g4_qwen7b_qprm",
           "g2_qwen15_sky", "g2_phi35_sky", "g3_qwen15_sky", "g3_qwen7b_sky", "g4_qwen7b_sky"]
S_PAIRS = ["s1_code_ut", "s1_code_qprm", "s1_code_sky", *(f"{r}_{c}" for r in ("s2_qwen14b", "s3_llama8b", "s4_mistral7b")
                                                         for c in ("qprm", "sky"))]   # amendment 10 (scale-up)


def confirmatory_g() -> None:
    """H16-H18 (amendments 7/8: share loop, stage 85) and H16'-H20 (amendment 9: learned free loop, frontier
    matching, hybrid; stage 87) on the G2-G4 pairs; a pair without checker scores is reported missing."""
    H = ROOT / "results/hybrid"
    rows, out = [], {}
    f = lambda g: f"{g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]"  # noqa: E731
    for r in G_PAIRS + S_PAIRS:
        if not (H / r / "summary.json").exists():
            out[r] = "pending"     # round 6: Skywork re-scored after its memory fix; a pair without an analysis is pending
            rows.append(f"| {r} | {out[r]} |" + " |" * 9)
            continue
        s = json.loads((H / r / "summary.json").read_text())
        R, G = s["rules"], s["gains"]
        g = lambda k: [G[k]["gain"], *G[k]["ci95"]]  # noqa: E731
        lac = max(R[k]["p_violation"] for k in R if k.startswith("lac@"))
        hyb = max(R[k]["p_violation"] for k in R if k.startswith("hyb@"))
        v = {"accuracy": s["accuracy"], "saturated": s["accuracy"] > 0.85, **loop85(r), "rho": s["rho"],
             "relaunched": r.startswith("g") and r.endswith("_sky"),   # Skywork crashed in round 5; scores from the round-6 relaunch (deviation)
             "H16'": g("vc-lac(calls)"), "H17'": g("vc-lac(flops)"), "H18' max P(viol) lac": lac,
             "H19 hyb-lac(flops)": g("hyb-lac(flops)"), "H19 hyb-vc(flops)": g("hyb-vc(flops)"), "H20 max P(viol) hyb": hyb}
        v["H19"] = v["H19 hyb-lac(flops)"][1] > 0 and v["H19 hyb-vc(flops)"][1] > 0
        out[r] = v
        pf = lambda b: "pass" if b else "fail"  # noqa: E731
        rows.append(f"| {r} | {s['accuracy']:.2f}{' (sat.)' if v['saturated'] else ''} | "
                    f"{' / '.join(pf(v[h]) if h in v else '-' for h in ('H16', 'H17', 'H18'))} | {f(v[chr(72) + '16' + chr(39)])} | "
                    f"{f(v[chr(72) + '17' + chr(39)])} | {pf(lac <= 0.10)} ({lac:.3f}) | {f(v['H19 hyb-lac(flops)'])} | "
                    f"{f(v['H19 hyb-vc(flops)'])} | {pf(v['H19'])} | {pf(hyb <= 0.10)} ({hyb:.3f}) |")
    if "s1_code_ut" in out and out["s1_code_ut"] != "pending":     # H21: exact checker (rho = 0), H17' on S1/ut
        out["s1_code_ut"]["H21"] = out["s1_code_ut"]["H17'"][1] > 0
    out["decision"] = decision(out)
    (C / "hypotheses_g.json").write_text(json.dumps(out, indent=1))
    md = ["| pair | acc. | H16/H17/H18 (am. 7-8) | H16' VC-free (calls) | H17' VC-free (FLOPs) | H18' | H19 hyb-free (FLOPs) | "
          "H19 hyb-VC (FLOPs) | H19 | H20 |", "|---|---|---|---|---|---|---|---|---|---|", *rows]
    md += ["", "Decision rule (amendments 7/9/10: H17' on at least two thirds of the registered pairs; missing pairs are "
           "reported, not counted as passes):"]
    md += [f"- {k}: {v['pass']}/{v['analysed']} analysed pass ({v['registered']} registered, {v['pending']} pending); "
           f"rule {'met' if v['met'] else 'not met'}{' among analysed pairs' if v['pending'] else ''}" for k, v in out["decision"].items()]
    (C / "hypotheses_g.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def decision(out: dict) -> dict:
    """H17' counts for amendment 10's decision rule: (1) the nine scale-up pairs, (2) pooled with G2-G4's registered
    (Qwen PRM) pairs, and a sensitivity set adding G2-G4's Skywork pairs (deviation)."""
    sets = {"scale-up (amendment 10)": S_PAIRS, "pooled: scale-up + G2-G4 registered": S_PAIRS + G_PAIRS[:5],
            "sensitivity: pooled + G2-G4 Skywork (deviation)": S_PAIRS + G_PAIRS}
    res = {}
    for k, ps in sets.items():
        done = [p for p in ps if isinstance(out.get(p), dict)]
        n = sum(out[p]["H17'"][1] > 0 for p in done)
        res[k] = {"registered": len(ps), "analysed": len(done), "pending": len(ps) - len(done), "pass": int(n),
                  "met": 3 * n >= 2 * len(done) if len(done) else False, "met_even_if_pending_fail": 3 * n >= 2 * len(ps),
                  "met_even_if_pending_pass": 3 * (n + len(ps) - len(done)) >= 2 * len(ps)}
    return res


def main() -> None:
    out = {"confirmatory": {r: evaluate(r) for r in CONF if (C / r).exists()},
           "confirmatory G2-G4": {r: evaluate(r) for r in CONF_G if (C / r / "summary.json").exists()},
           "confirmatory scale-up": {r: evaluate(r) for r in S_PAIRS if (C / r / "summary.json").exists()},
           "exploratory": {r: evaluate(r) for r in EXPL}}
    (C / "hypotheses.json").write_text(json.dumps(out, indent=1))
    md = ["| set | run | H5 | H6 | H7 | H10 | H11 | H12 | H15 | H16* | H17* | H18* | combo-wvote | wvote-vote | wvotek-vote | max P(viol) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"  # noqa: E731
    for st, runs in out.items():
        for r, v in runs.items():
            hs = ["pass" if v[h] else "fail" for h in ("H5", "H6", "H7", "H10", "H11", "H12", "H15")]
            hs[5] += "" if v["H12 registered scope"] else " (expl.)"
            hs += [("pass" if v[h] else "fail") if h in v else "-" for h in ("H16", "H17", "H18")]
            md.append(f"| {st} | {r} | " + " | ".join(hs)
                      + f" | {f(v['H5 combo@3-wvote@3'])} | {f(v['H6 wvote@3-vote@3'])} | {f(v['H11 wvotek@3-vote@3'])} | "
                      f"{v['H7 max P(risk>eps)'][0]:.3f} ({v['H7 max P(risk>eps)'][1]}) |")
    md += ["", "H12 registered only for PRM-checked MATH-500 runs; (expl.) = outside that scope. *H16-H18 (amendment 7) are",
           "confirmatory only on G2-G4 (stage 85, amendment 7/8 form; also in hypotheses_g.md); on R1-R4 and the",
           "earlier runs they are exploratory.",
           "Gains: mean of the two-level bootstrap replicates [2.5%, 97.5%]; the mean can lie outside the interval when",
           "fewer than 2.5% of replicates differ (r3_gsm8k_qwenmath15_prm wvotek-vote: 2 of 200 replicates, see",
           "r3_gsm8k_qwenmath15_prm/bootstrap_outliers.md, stage 89)."]
    (C / "hypotheses.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["g"]:
        confirmatory_g()
    else:
        main()
