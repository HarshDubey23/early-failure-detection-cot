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
JUDGE = ("Problem:\n{p}\n\nProposed solution:\n{s}\n\nIs the final answer of the proposed solution correct? "
         "Answer with only Yes or No.")
N = {"qwen1.5": 1.54e9, "qwen7": 7.62e9, "phi3.5": 3.82e9, "shepherd": 7.24e9}
RUNS = {  # run: samples, generator (params, tokenizer, template), checker (params, tokenizer, kind)
    "math_qwen15_prm": ("results/inflation/prm_samples.jsonl", "qwen1.5", "qwen", QWEN, "shepherd", "mistral", "prm"),
    "math_judge_qwen15": ("data/external/kaggle/verifier-llmjudge/exp/samples.jsonl", "qwen1.5", "qwen", QWEN,
                          "qwen7", "qwen", "judge"),
    "math_phi35": ("data/external/kaggle/prm-phi35/prm/samples.jsonl", "phi3.5", "phi", PHI, "shepherd", "mistral", "prm"),
}


def steps(text: str) -> list:
    parts = [p.strip().replace("ки", "") for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(parts) < 2:
        parts = [p.strip().replace("ки", "") for p in text.split("\n") if p.strip()]
    return parts[:40] or [text.strip() or "(empty)"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True, help="dir with qwen.json, phi.json, mistral.json, math500.jsonl")
    args = ap.parse_args()
    T = {k: Tokenizer.from_file(str(Path(args.tok) / f"{k}.json")) for k in ("qwen", "phi", "mistral")}
    prob = {r["unique_id"]: r["problem"] for r in map(json.loads, open(Path(args.tok) / "math500.jsonl"))}
    n = lambda tk, s: len(T[tk].encode(s, add_special_tokens=False).ids)  # noqa: E731
    out = {}
    for run, (path, g, gtok, tmpl, c, ctok, kind) in RUNS.items():
        d = pd.read_json(ROOT / path, lines=True)
        pr = {pid: n(gtok, tmpl.format(u=prob[pid] + INSTR)) for pid in d.problem_id.unique()}
        P = d.problem_id.map(pr).mean()
        C = d.text.fillna("").map(lambda t: n(gtok, t)).mean()
        if kind == "prm":
            X = [n(ctok, prob[p] + " " + "".join(f"Step {j + 1}: {s} ки\n" for j, s in enumerate(steps(t))))
                 for p, t in zip(d.problem_id, d.text.fillna(""))]
        else:
            X = [n(ctok, QWEN.format(u=JUDGE.format(p=prob[p], s=t[-6000:]))) + 1 for p, t in zip(d.problem_id, d.text.fillna(""))]
        X = float(pd.Series(X).mean())
        gen, chk = 2 * N[g] * (P + C), 2 * N[c] * X
        out[run] = {"prompt_tokens": float(P), "completion_tokens": float(C), "checker_tokens": X,
                    "param_ratio": N[c] / N[g], "flops_ratio": chk / gen}
        print(run, {k: round(v, 2) for k, v in out[run].items()})
    p = ROOT / "results/certified_consistency/token_cost.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
