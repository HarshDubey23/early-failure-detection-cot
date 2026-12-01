"""Stage 82 (CPU, seconds): FLOPs-based checker cost from token counts (amendment 5).

FLOPs per call = 2 N x tokens processed (dense forward; attention FLOPs and the prefill/decode speed gap ignored).
  generator call: 2 N_gen (prompt + completion tokens)      checker call: 2 N_chk (checker input tokens)
ratio = mean checker FLOPs / mean generator FLOPs, i.e. a checker call in generator calls.
Prompts are rebuilt as the kernels build them (chat template + problem + the boxed-answer instruction); completion
tokens are the stored solution text (stored text is capped at 4,000 characters, so long solutions are undercounted
slightly). Tokenizer files (tokenizer.json from the Hugging Face hub) and MATH-500 test.jsonl are read from --tok.

Output: results/certified_consistency/token_cost.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
INSTR = "\nPlease reason step by step, and put your final answer within \\boxed{}."
QWEN = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n")
PHI = "<|user|>\n{u}<|end|>\n<|assistant|>\n"
DSM = "<｜begin▁of▁sentence｜>User: {u}\n\nAssistant:"
JUDGE = ("Problem:\n{p}\n\nProposed solution:\n{s}\n\nIs the final answer of the proposed solution correct? "
         "Answer with only Yes or No.")
N = {"qwen1.5": 1.54e9, "qwen7": 7.62e9, "phi3.5": 3.82e9, "shepherd": 7.24e9, "dsmath7": 6.91e9,
     "qwen14": 14.77e9, "llama8": 8.03e9, "mistral7": 7.25e9}   # scale-up (amendment 10): total parameters
K = "data/external/kaggle/"
RUNS = {  # run: samples, generator (params, tokenizer, template), checker (params, tokenizer, kind)
    "math_qwen15_prm": ("results/inflation/prm_samples.jsonl", "qwen1.5", "qwen", QWEN, "shepherd", "mistral", "prm"),
    "math_judge_qwen15": ("data/external/kaggle/verifier-llmjudge/exp/samples.jsonl", "qwen1.5", "qwen", QWEN,
                          "qwen7", "qwen", "judge"),
    "math_phi35": ("data/external/kaggle/prm-phi35/prm/samples.jsonl", "phi3.5", "phi", PHI, "shepherd", "mistral", "prm"),
    # R1-R4 (amendments 3-4): problems and full solution texts from generations.jsonl; the R kernels truncated the
    # PRM input at 2,048 tokens, so checker tokens are capped there. R3's generator is Qwen2.5-Math-1.5B-Instruct
    # (Qwen tokenizer; its default system prompt differs from QWEN's by a few tokens). R4's texts are byte-level
    # encoded and are decoded first (scripts/86_r4_decode.py).
    "r1_math_qwen7b_prm": (K + "cc-math-qwen7b/exp/generations.jsonl", "qwen7", "qwen", QWEN, "shepherd", "mistral", "prm"),
    "r1_math_qwen7b_judge": (K + "cc-math-qwen7b/exp/generations.jsonl", "qwen7", "qwen", QWEN, "qwen7", "qwen", "judge"),
    "r2_gsm8k_qwen15_prm": (K + "cc-gsm8k-qwen15/exp/generations.jsonl", "qwen1.5", "qwen", QWEN, "shepherd", "mistral", "prm"),
    "r2_gsm8k_qwen15_judge": (K + "cc-gsm8k-qwen15/exp/generations.jsonl", "qwen1.5", "qwen", QWEN, "qwen7", "qwen", "judge"),
    "r3_gsm8k_qwenmath15_prm": (K + "cc-gsm8k-qwenmath15/exp/generations.jsonl", "qwen1.5", "qwen", QWEN, "shepherd", "mistral", "prm"),
    "r3_gsm8k_qwenmath15_judge": (K + "cc-gsm8k-qwenmath15/exp/generations.jsonl", "qwen1.5", "qwen", QWEN, "qwen7", "qwen", "judge"),
    "r4_math_dsmath7b_prm": (K + "cc-math500-dsmath7b/exp/samples_decoded.jsonl", "dsmath7", "dsmath", DSM, "shepherd", "mistral", "prm"),
}
CAP = {"prm": 2048, "judge": 3072}     # R-kernel truncation (prm: tokenizer max_length; judge: vLLM context)


def steps(text: str) -> list:
    parts = [p.strip().replace("ки", "") for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(parts) < 2:
        parts = [p.strip().replace("ки", "") for p in text.split("\n") if p.strip()]
    return parts[:40] or [text.strip() or "(empty)"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True, help="dir with qwen.json, phi.json, mistral.json, dsmath.json, math500.jsonl")
    args = ap.parse_args()
    T = {k: Tokenizer.from_file(str(Path(args.tok) / f"{k}.json")) for k in ("qwen", "phi", "mistral", "dsmath")}
    prob = {r["unique_id"]: r["problem"] for r in map(json.loads, open(Path(args.tok) / "math500.jsonl"))}
    n = lambda tk, s: len(T[tk].encode(s, add_special_tokens=False).ids)  # noqa: E731
    out = {}
    for run, (path, g, gtok, tmpl, c, ctok, kind) in RUNS.items():
        d = pd.read_json(ROOT / path, lines=True)
        cap = CAP[kind] if run.startswith("r") else 10 ** 9
        if "problem" in d:
            prob.update(dict(zip(d.problem_id, d.problem)))
        pr = {pid: n(gtok, tmpl.format(u=prob[pid] + INSTR)) for pid in d.problem_id.unique()}
        P = d.problem_id.map(pr).mean()
        C = d.text.fillna("").map(lambda t: n(gtok, t)).mean()
        if kind == "prm":
            X = [min(cap, n(ctok, prob[p] + " " + "".join(f"Step {j + 1}: {s} ки\n" for j, s in enumerate(steps(t)))))
                 for p, t in zip(d.problem_id, d.text.fillna(""))]
        else:
            X = [min(cap, n(ctok, QWEN.format(u=JUDGE.format(p=prob[p], s=t[-6000:]))) + 1)
                 for p, t in zip(d.problem_id, d.text.fillna(""))]
        X = float(pd.Series(X).mean())
        gen, chk = 2 * N[g] * (P + C), 2 * N[c] * X
        out[run] = {"prompt_tokens": float(P), "completion_tokens": float(C), "checker_tokens": X,
                    "param_ratio": N[c] / N[g], "flops_ratio": chk / gen}
        print(run, {k: round(v, 2) for k, v in out[run].items()})
    p = ROOT / "results/certified_consistency/token_cost.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")


# G2-G4 (amendment 9 (g)): counts saved by the kernels; G2 reuses the generator counts of the same generations above
NG = {"qprm": 7.62e9, "sky": 1.54e9}
G_RUNS = {"g2_qwen15": ("cc2-rescore-math500", "qwen1.5", "qwen15_math500|math_qwen15_prm"),
          "g2_phi35": ("cc2-rescore-math500", "phi3.5", "phi35_math500|math_phi35"),
          "g3_qwen15": ("cc2-rescore-qwen15-n32", "qwen1.5", None), "g3_qwen7b": ("cc2-rescore-qwen7b-n32", "qwen7", None),
          "g4_qwen7b": ("cc2-rescore-olympiad-qwen7b", "qwen7", None),
          # amendment 10 scale-up (AWQ weights are int4 but the matmuls count the same parameters)
          "s2_qwen14b": ("cc3-math500-qwen14b-awq", "qwen14", None), "s3_llama8b": ("cc3-math500-llama8b", "llama8", None),
          "s4_mistral7b": ("cc3-math500-mistral7b", "mistral7", None),
          "s1_code": ("cc3-code-qwencoder7b", "qwen7", None)}   # Qwen2.5-Coder-7B: same size as Qwen2.5-7B; ut costs 0


def g_runs() -> None:
    old = json.loads((ROOT / "results/certified_consistency/token_cost.json").read_text())
    out = {}
    for run, (kern, g, pref) in G_RUNS.items():
        f = ROOT / K / kern / "exp/samples.jsonl"
        if not f.exists():
            continue
        d = pd.read_json(f, lines=True)
        if pref:          # G2: rescored old generations; problem ids carry the source run as prefix
            d = d[d.problem_id.str.startswith(pref.split("|")[0] + "|")]
            o = old[pref.split("|")[1]]
            gen_tok = o["prompt_tokens"] + o["completion_tokens"]
        else:
            gen_tok = float((d.prompt_tokens + d.completion_tokens).mean())
        for c in NG:
            if f"{c}_tokens" in d and d[f"{c}_tokens"].notna().mean() > 0.9:      # a crashed checker pass is missing
                x = float(d[f"{c}_tokens"].mean())
                out[f"{run}_{c}"] = {"generator_tokens": gen_tok, "checker_tokens": x,
                                     "flops_ratio": NG[c] * x / (N[g] * gen_tok)}
                print(run, c, out[f"{run}_{c}"])
    (ROOT / "results/certified_consistency/token_cost_g.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["g"]:
        g_runs()
    else:
        main()
