"""Stage 62 (CPU, exploratory; added after Run D data, not preregistered): does a reasoning model's own
reflection ("Wait", "Alternatively", "Hmm", ...) repair a failure that is already being decided?

Wolf, Wies & Shashua (2026) show that sequential reflective search beats parallel sampling only if
reflections reliably find earlier mistakes. Run D's on-policy value curves v_t = P(correct | prefix up
to t) measure this directly: if reflections repair, v should rise across stretches of reasoning that
reflect a lot, and recover after its largest drop.

Two values per cut:
  v      share of the m continuations that are correct (the preregistered quantity)
  v_fin  share correct among continuations that finished within the budget. A later cut leaves less
         budget, so v falls partly mechanically; v_fin removes most of that (it is P(correct | concluded)).

Analyses (problem-level bootstrap, 2,000 resamples):
  A1  recovery: of traces whose v drops by >= 3/8 between two cuts, the share that later climb back to
      within 1/8 of the pre-drop value, and how many reflection markers they wrote after the drop
  A2  within-position association: change in v (and v_fin) over an interval vs reflection markers per
      1,000 characters in it, centred within cut position (cut-position fixed effects)
  A3  reflection rate before vs after the largest drop

Usage:  python scripts/62_reflection_analysis.py --data data/external/run_d --model DeepSeek-R1-Distill-Qwen-1.5B
Output: results/run_d/reflection/{summary.json,summary.md}
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MARKER = re.compile(r"(?m)^\s*(?:But wait|Wait|Hmm|Alternatively|Hold on|Let me (?:check|verify|double-check|re-?examine))\b")
N_BOOT = 2000


def load(data: Path, name: str) -> list:
    traces = {}
    for f in sorted(data.glob(f"traces.{name}.s*.jsonl")):
        for line in open(f, encoding="utf-8"):
            t = json.loads(line)
            traces[t["problem_id"]] = t
    rows = {}
    for f in sorted(data.glob(f"rollouts.{name}.s*.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            rows.setdefault(r["problem_id"], []).append(r)
    curves = []
    for pid, rs in rows.items():
        body = traces[pid]["text"].split("</think>")[0]
        pts = []
        for r in sorted(rs, key=lambda r: r["cut"]):
            if r.get("ended"):                 # reasoning ended before the cut: the trace itself, which failed
                pts.append((len(body), 0.0, 0.0))
                break
            if not r["m"]:
                continue
            fin = [c for c, f in zip(r["correct"], r["finish"]) if f == "stop"]
            pts.append((r.get("prefix_chars", 0), float(np.mean(r["correct"])), float(np.mean(fin)) if fin else np.nan))
        if len(pts) >= 2:
            curves.append({"pid": pid, "body": body, "pts": pts})
    return curves


def markers(body: str, a: int, b: int) -> int:
    return len(MARKER.findall(body[a:b]))


def analyse(curves: list) -> dict:
    a1, a2, a3 = [], [], []
    for c in curves:
        pos, v, vf = zip(*c["pts"])
        dv = np.diff(v)
        for i in range(len(dv)):
            n_chars = max(pos[i + 1] - pos[i], 1)
            a2.append((c["pid"], i, dv[i], vf[i + 1] - vf[i], 1000 * markers(c["body"], pos[i], pos[i + 1]) / n_chars))
        j = int(np.argmin(dv))
        if dv[j] <= -3 / 8:
            later = max(v[j + 1:])
            after = markers(c["body"], pos[j + 1], len(c["body"]))
            a1.append((c["pid"], float(later >= v[j] - 1 / 8), after))
        if dv[j] < 0 and 0 < pos[j + 1] < len(c["body"]):
            before = 1000 * markers(c["body"], 0, pos[j]) / max(pos[j], 1)
            aft = 1000 * markers(c["body"], pos[j + 1], len(c["body"])) / max(len(c["body"]) - pos[j + 1], 1)
            a3.append((c["pid"], before, aft))
    return {"a1": a1, "a2": a2, "a3": a3}


def slope(a2: list, col: int) -> float:
    """OLS slope of the column on marker density, both centred within cut position (fixed effects)."""
    arr = np.array([(i, r[col], r[4]) for r in a2 for i in [r[1]] if not np.isnan(r[col])])
    if len(arr) < 3:
        return float("nan")
    y, x = arr[:, 1].copy(), arr[:, 2].copy()
    for k in np.unique(arr[:, 0]):
        m = arr[:, 0] == k
        y[m] -= y[m].mean()
        x[m] -= x[m].mean()
    return float((x * y).sum() / max((x * x).sum(), 1e-12))


def stats(res: dict) -> dict:
    a1 = np.array([r[1:] for r in res["a1"]]) if res["a1"] else np.zeros((0, 2))
    a3 = np.array([r[1:] for r in res["a3"]]) if res["a3"] else np.zeros((0, 2))
    return {"n_big_drops": int(len(a1)), "recovered_share": float(a1[:, 0].mean()) if len(a1) else float("nan"),
            "markers_after_drop_mean": float(a1[:, 1].mean()) if len(a1) else float("nan"),
            "slope_dv_per_marker_density": slope(res["a2"], 2), "slope_dvfin_per_marker_density": slope(res["a2"], 3),
            "n_intervals": len(res["a2"]), "n_drop_traces": int(len(a3)),
            "marker_rate_before_drop": float(a3[:, 0].mean()) if len(a3) else float("nan"),
            "marker_rate_after_drop": float(a3[:, 1].mean()) if len(a3) else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="results/run_d")
    ap.add_argument("--model", default="DeepSeek-R1-Distill-Qwen-1.5B")
    args = ap.parse_args()
    curves = load(Path(args.data), args.model)
    point = stats(analyse(curves))
    rng = np.random.default_rng(62)
    boots = []
    for _ in range(N_BOOT):
        boots.append(stats(analyse([curves[i] for i in rng.integers(0, len(curves), len(curves))])))
    ci = {k: [point[k], *np.nanquantile([b[k] for b in boots], [0.025, 0.975]).tolist()]
          for k in point if isinstance(point[k], float)}
    out = {"model": args.model, "n_traces": len(curves), "exploratory": True, "point_and_95ci": ci,
           "counts": {k: v for k, v in point.items() if isinstance(v, int)}}
    d = ROOT / "results" / "run_d" / "reflection"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"summary.{args.model}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    lines = [f"# Reflection vs value curve, {args.model} (exploratory, {len(curves)} failed traces)", "",
             "| quantity | estimate | 95% CI |", "|---|---|---|"]
    lines += [f"| {k} | {v[0]:.3f} | [{v[1]:.3f}, {v[2]:.3f}] |" for k, v in ci.items()]
    (d / f"summary.{args.model}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), "\n", out["counts"])


if __name__ == "__main__":
    main()
