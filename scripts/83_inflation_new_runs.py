"""Stage 83 (CPU, ~1 min): H9 of amendment 3, retry inflation in R1-R4: the wrong share among checker passes
(P(correct) > 0.5) on the first attempt vs on a retry after a rejection, with stage 80's estimator.
Round 6: also G2-G4 with the Qwen PRM (amendment 5 applies H9 to them; the Skywork scores are missing).
Output: results/certified_consistency/inflation_new_runs.json"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s80", ROOT / "scripts/80_paper2_figures.py")
s80 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s80)
K = ROOT / "data/external/kaggle"
out = {}
for run in ("cc-math-qwen7b", "cc-gsm8k-qwen15", "cc-gsm8k-qwenmath15", "cc-math500-dsmath7b"):
    f = "exp/samples_decoded.jsonl" if run == "cc-math500-dsmath7b" else "exp/samples.jsonl"   # R4: stage 86
    d = pd.read_json(K / run / f, lines=True)
    if "judge" not in d:
        d["judge"] = np.nan
    for chk in ("prm", "judge"):
        if d[chk].isna().all():
            continue
        r = s80.inflation(d.assign(prm_min=d[chk].astype(float).fillna(0.0)), np.random.default_rng(83))
        out[f"{run}/{chk}"] = r
        print(run, chk, {k: [round(x, 3) for x in v[:3]] + [v[3]] for k, v in r.items()})
G = {"g2_qwen15": "cc2-rescore-math500/exp/samples_qwen15.jsonl", "g2_phi35": "cc2-rescore-math500/exp/samples_phi35.jsonl",
     "g3_qwen15": "cc2-rescore-qwen15-n32/exp/samples.jsonl", "g3_qwen7b": "cc2-rescore-qwen7b-n32/exp/samples.jsonl",
     "g4_qwen7b": "cc2-rescore-olympiad-qwen7b/exp/samples.jsonl"}
for run, f in G.items():
    d = pd.read_json(K / f, lines=True)
    r = s80.inflation(d.assign(prm_min=d["qprm"].astype(float).fillna(0.0)), np.random.default_rng(83))
    out[f"{run}/qprm"] = r
    print(run, "qprm", {k: [round(x, 3) for x in v[:3]] + [v[3]] for k, v in r.items()})
(ROOT / "results/certified_consistency/inflation_new_runs.json").write_text(json.dumps(out, indent=2))
