"""Stage 84 (CPU, seconds): evaluate H5-H8, H10-H12 and H15 (amendments 3, 5, 6) on the stage 81 summaries of the
confirmatory runs R1-R4, and the same quantities on the earlier (exploratory) runs for reference. H9 is stage 83.
Output: results/certified_consistency/hypotheses.{json,md}"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "results/certified_consistency"
CONF = ["r1_math_qwen7b_prm", "r1_math_qwen7b_judge", "r2_gsm8k_qwen15_prm", "r2_gsm8k_qwen15_judge",
        "r3_gsm8k_qwenmath15_prm", "r3_gsm8k_qwenmath15_judge", "r4_math_dsmath7b_prm"]
EXPL = ["math_qwen15_prm", "math_judge_qwen15", "math_phi35", "hotpot_qwen7b", "hotpot_phi35"]
H7_RULES = ("vote", "wvote", "check", "combo")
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
            "H11 wvotek@3-vote_rt@3": g["wvotek@3-vote_rt@3"], "H11": g["wvotek@3-vote_rt@3"][1] > 0,
            "H12 P(viol) single/car/vc": [r[k]["p_violation"] for k in ("single", "car", "vc")],
            "H12": r["single"]["p_violation"] > 0.10 and max(r["car"]["p_violation"], r["vc"]["p_violation"]) <= 0.10,
            "H15 P(viol) loop/vc_loop": [r[k]["p_violation"] for k in ("loop", "vc_loop")],
            "H15 loop-car": g["loop-car"],
            "H15": max(r["loop"]["p_violation"], r["vc_loop"]["p_violation"]) <= 0.10 and g["loop-car"][1] > 0,
            "coverage@0.2": {k: round(r[k]["coverage"], 3) for k in ("vote@3", "vote_rt@3", "wvote@3", "wvotek@3",
                             "combo@3", "vote@8", "vote_rt@8", "single", "loop", "car", "vc", "vc_loop")},
            "combo@3-wvotek@3": g["combo@3-wvotek@3"]}


def main() -> None:
    out = {"confirmatory": {r: evaluate(r) for r in CONF if (C / r).exists()},
           "exploratory": {r: evaluate(r) for r in EXPL}}
    (C / "hypotheses.json").write_text(json.dumps(out, indent=1))
    md = ["| set | run | H5 | H6 | H7 | H10 | H11 | H12 | H15 | combo-wvote | wvote-vote | wvotek-vote_rt | max P(viol) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"  # noqa: E731
    for st, runs in out.items():
        for r, v in runs.items():
            md.append(f"| {st} | {r} | " + " | ".join("pass" if v[h] else "fail" for h in ("H5", "H6", "H7", "H10", "H11", "H12", "H15"))
                      + f" | {f(v['H5 combo@3-wvote@3'])} | {f(v['H6 wvote@3-vote@3'])} | {f(v['H11 wvotek@3-vote_rt@3'])} | "
                      f"{v['H7 max P(risk>eps)'][0]:.3f} ({v['H7 max P(risk>eps)'][1]}) |")
    (C / "hypotheses.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
