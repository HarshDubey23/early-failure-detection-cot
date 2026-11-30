"""Stage 63 (CPU, ~1 min): does a reflection spike tell a reasoning model when to restart? (exploratory)

Offline replay on real samples. Per MATH-500 problem we have 5 complete, independent samples from the same
model, prompt, sampling and 6,144-token budget: the Run D trace plus 4 restart-bank samples (new seeds).
A policy runs them in order and may abort the current sample and start the next; the last one always runs
to the end. It is charged every token it generates, on every problem, including those the first sample
solved. Token positions of markers are estimated from character offsets (chars x gen_tokens / len(text)).

  single         the first sample, never aborted
  cap(L)         abort any sample still running at L tokens (no signal: the matched-compute baseline)
  reflect(th)    abort when >= th reflection markers ("Wait", "Hmm", ...; stage 62) fall within 512 tokens
  placebo(th)    the same abort rate and timing as reflect(th), but each sample's abort position is taken from
                 the same attempt of a randomly chosen other problem: the matched-compute control

The question: does reflect(th) beat placebo(th)? If the reflection signal carries information about this
sample, aborting where it fires should help more than aborting at an equally likely, unrelated time.
Point estimate: mean over 200 permutations; 95% CI: bootstrap over problems with a fresh permutation each.
cap(L) is reported for reference only: it aborts every sample, so it never spends less than ~7k tokens.
  length(L)      abort the first sample if it is still running at L tokens, then run the next to the end:
                 a signal-free "this is taking too long" rule whose cost spans reflect's range

    python scripts/63_restart_replay.py --data data/external/run_d_full --bank <dir with bank*.jsonl> --model <name>
Output: results/run_d/replay/summary.<model>.{json,md}
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("s62", ROOT / "scripts" / "62_reflection_analysis.py")
s62 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s62)
MARKER = s62.MARKER
WINDOW, MIN_POS, MAX_GEN = 512, 256, 6144
CAPS = [1024, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120, 5632, 6144]
THETAS = [3, 4, 5, 6, 8, 10, 12]
N_BOOT, N_PERM = 300, 100


def sample(r: dict) -> dict:
    """gen_tokens, correct, and the estimated token position of every reflection marker."""
    text, n = r["text"], int(r["gen_tokens"])
    pos = [m.start() * n / max(len(text), 1) for m in MARKER.finditer(text)]
    return {"tokens": n, "correct": bool(r["correct"]), "markers": np.array(pos)}


def trigger(s: dict, theta: int) -> float | None:
    """First token position where >= theta markers fall within the trailing WINDOW tokens, or None."""
    p = s["markers"]
    for i in range(len(p)):
        if p[i] >= MIN_POS and np.sum((p > p[i] - WINDOW) & (p <= p[i])) >= theta:
            return float(p[i])
    return None


def run(samples: list, abort_at) -> tuple:
    """(correct, tokens) of a policy; abort_at(sample) -> token position to abort at, or None."""
    spent = 0.0
    for j, s in enumerate(samples):
        a = abort_at(s) if j < len(samples) - 1 else None
        if a is not None and a < s["tokens"]:
            spent += a
            continue
        return s["correct"], spent + s["tokens"]
    raise AssertionError("unreachable: the last sample is never aborted")


def curves(problems: list) -> dict:
    """Per policy: arrays (n_problems,) of correct and tokens."""
    out = {"single": [run(p[:1], lambda s: None) for p in problems]}
    for L in CAPS:
        out[f"cap{L}"] = [run(p, lambda s, L=L: L) for p in problems]
    for th in THETAS:
        out[f"reflect{th}"] = [run(p, lambda s, th=th: trigger(s, th)) for p in problems]
    return {k: (np.array([c for c, _ in v], float), np.array([t for _, t in v], float)) for k, v in out.items()}


def length_first(samples: list, L: int) -> tuple:
    if samples[0]["tokens"] > L:
        return samples[1]["correct"], L + samples[1]["tokens"]
    return samples[0]["correct"], samples[0]["tokens"]


def positions(problems: list, theta: int) -> np.ndarray:
    """(problems, samples) trigger positions; NaN where the trigger never fires."""
    return np.array([[np.nan if (t := trigger(s, theta)) is None else t for s in p] for p in problems])


def run_at(problems: list, pos: np.ndarray, idx) -> tuple:
    """Accuracy and tokens on rows idx when sample j of problem i aborts at pos[i, j] (NaN = never)."""
    res = [run_positions(problems[i], pos[k]) for k, i in enumerate(idx)]
    return np.mean([c for c, _ in res]), np.mean([t for _, t in res])


def run_positions(samples: list, pos) -> tuple:
    it = iter(pos)
    return run(samples, lambda s: (lambda a: None if np.isnan(a) else a)(next(it)))


def placebo(pos: np.ndarray, rng) -> np.ndarray:
    """Each attempt's abort positions shuffled across problems: same rate and timing, unrelated content."""
    return np.stack([pos[rng.permutation(len(pos)), j] for j in range(pos.shape[1])], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/external/run_d_full")
    ap.add_argument("--bank", required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    traces = {}
    for f in glob.glob(str(Path(args.data) / f"traces.{args.model}.s*.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            traces[r["problem_id"]] = r
    bank = {}
    for f in glob.glob(str(Path(args.bank) / "bank*.jsonl")):
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            bank.setdefault(r["problem_id"], {})[r["k"]] = r
    pids = sorted(p for p in traces if len(bank.get(p, {})) == 4)
    problems = [[sample(traces[p])] + [sample(bank[p][k]) for k in range(4)] for p in pids]
    C = curves(problems)
    rng = np.random.default_rng(63)
    allidx = np.arange(len(problems))
    res = {"model": args.model, "n_problems": len(problems),
           "single": {"acc": float(C["single"][0].mean()), "tokens": float(C["single"][1].mean())},
           "oracle_any_of_5": float(np.mean([any(s["correct"] for s in p) for p in problems])),
           "cap": {L: {"acc": float(C[f"cap{L}"][0].mean()), "tokens": float(C[f"cap{L}"][1].mean())} for L in CAPS},
           "reflect": {},
           "length": {L: dict(zip(("acc", "tokens"), map(float, np.mean([length_first(p, L) for p in problems], axis=0))))
                      for L in range(1024, MAX_GEN + 1, 512)}}
    for th in THETAS:
        acc, tok = C[f"reflect{th}"]
        pos = positions(problems, th)
        pl = [run_at(problems, placebo(pos, rng), allidx) for _ in range(N_PERM)]
        pl_acc, pl_tok = float(np.mean([a for a, _ in pl])), float(np.mean([t for _, t in pl]))
        diffs = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(problems), len(problems))
            a, _ = run_at(problems, placebo(pos, rng)[i], i)
            diffs.append(acc[i].mean() - a)
        lo, hi = np.quantile(diffs, [0.025, 0.975])
        res["reflect"][th] = {"acc": float(acc.mean()), "tokens": float(tok.mean()), "placebo_acc": pl_acc,
                              "placebo_tokens": pl_tok, "gain_vs_placebo": float(acc.mean() - pl_acc),
                              "gain_ci": [float(lo), float(hi)],
                              "aborted_share_first": float(np.mean(~np.isnan(pos[:, 0])))}
    out = ROOT / "results" / "run_d" / "replay"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"summary.{args.model}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = [f"# Restart replay, {args.model} (exploratory, {len(problems)} problems, 5 real samples each)", "",
          f"single sample: accuracy {res['single']['acc']:.3f} at {res['single']['tokens']:.0f} tokens; "
          f"any of 5 correct: {res['oracle_any_of_5']:.3f}", "",
          "| trigger | reflect acc | reflect tokens | placebo acc | placebo tokens | gain vs placebo [95% CI] | first sample aborted |",
          "|---|---|---|---|---|---|---|"]
    for th, x in res["reflect"].items():
        md.append(f"| >= {th} markers / 512 tok | {x['acc']:.3f} | {x['tokens']:.0f} | {x['placebo_acc']:.3f} | {x['placebo_tokens']:.0f} | "
                  f"{x['gain_vs_placebo']:+.3f} [{x['gain_ci'][0]:+.3f}, {x['gain_ci'][1]:+.3f}] | {x['aborted_share_first']:.2f} |")
    md += ["", "Signal-free length rule (abort the first sample at L tokens, run the next to the end):", "",
           "| L | accuracy | mean tokens |", "|---|---|---|"]
    md += [f"| {L} | {x['acc']:.3f} | {x['tokens']:.0f} |" for L, x in res["length"].items()]
    md += ["", "Reference only (aborts every sample, so it cannot match reflect's cost):", "",
           "| cap L | accuracy | mean tokens |", "|---|---|---|"]
    md += [f"| {L} | {x['acc']:.3f} | {x['tokens']:.0f} |" for L, x in res["cap"].items()]
    (out / f"summary.{args.model}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
