
"""Exploratory, exact source/telemetry mismatch stress test on pinned RAGTruth."""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom

from audit_label_budget import (
    BUDGETS, CAPS, CUTOFFS, DETECTORS, TAIL, TARGETS,
    direct_rule, moments, null_projection, stat,
)

SALT = "retry-shift-v1|"
SLACK = .05
BASE = Path(__file__).resolve().parent

def read_sources(path):
    rows = {}
    for r in csv.DictReader(path.open(newline="", encoding="utf8")):
        key, task = r["source_id"], r["task"]
        if key not in rows:
            rows[key] = (task, [])
        assert rows[key][0] == task
        rows[key][1].append((float(r["score"]), int(r["halluc"])))
    assert len(rows) == 450 and sum(len(ps) for _, ps in rows.values()) == 2675
    return rows

def partition(data):
    ids = sorted(data, key=lambda k: hashlib.sha256((SALT+k).encode()).digest())
    folds = {f"fold{i}": ids[i::5] for i in range(5)}
    tasks = {t: sorted(k for k in ids if data[k][0] == t)
             for t in sorted({task for task, _ in data.values()})}
    for p, expected in ((folds, 90), (tasks, 150)):
        assert set().union(*map(set, p.values())) == set(ids)
        assert all(len(v) == expected for v in p.values())
    return {"hash": folds, "task": tasks}

def source_moments(rows, ids, cutoff, cap):
    out = []
    for i in ids:
        raw = rows[i][1]
        keep = [e for s, e in raw if s < cutoff]
        out.append((1/len(ids), len(raw), len(keep), sum(keep)))
    return moments(out, cap)

@lru_cache(maxsize=None)
def cp(n):
    x = np.arange(n+1)
    return (np.r_[0., beta.ppf(TAIL/2, x[1:], n-x[1:]+1)],
            np.r_[beta.ppf(1-TAIL/2, x[:-1]+1, n-x[:-1]), 1.])

def proj_rule(n, bad, good, delta=0.):
    lo, hi = cp(n)
    # Transport sensitivity: if |r_src-r_tar|<=delta, widening a source
    # interval by delta gives a valid target interval with the same coverage.
    lo, hi = np.maximum(0., lo-delta), np.minimum(1., hi+delta)
    return tuple((hi < max(a-1e-9,0)) | (lo > min(b+1e-9,1)) for a,b in (bad,good))

def guard_rule(n, bad, good):
    l1,u1 = cp(n//2)
    l2,u2 = cp(n-n//2)
    overlap = (l1[:,None] <= u2[None,:]) & (l2[None,:] <= u1[:,None])
    return tuple(m[:,None]&overlap for m in proj_rule(n//2,bad,good))

def analyze(data, output):
    output.mkdir(parents=True, exist_ok=True)
    results = []
    map_ref = None
    for detector, fname in DETECTORS:
        rows = read_sources(data/fname)
        partitions = partition(rows)
        if map_ref is None:
            map_ref = partitions
        else:
            assert partitions == map_ref
        for panel, groups in partitions.items():
            for cap in CAPS:
                for cutoff in CUTOFFS:
                    label_moments = {tag: source_moments(rows, ids, cutoff, cap) for tag,ids in groups.items()}
                    for target_bin, target_z in label_moments.items():
                        for limit in TARGETS:
                            bad = null_projection(target_z,cap,limit,True)
                            good = null_projection(target_z,cap,limit,False)
                            rz = target_z["rk"]
                            for B in BUDGETS:
                                target_prob = binom.pmf(np.arange(B+1),B,target_z["r1"])
                                target_capped = binom.pmf(np.arange(B+1),B,rz)
                                for src, source_z in label_moments.items():
                                    if src==target_bin:
                                        continue
                                    assert not (set(groups[src]) & set(groups[target_bin]))
                                    risk1 = source_z["r1"]
                                    gap = abs(risk1-target_z["r1"])
                                    src_prob = binom.pmf(np.arange(B+1),B,risk1)
                                    guard_prob = np.outer(binom.pmf(np.arange(B//2+1),B//2,risk1),
                                                         binom.pmf(np.arange(B-B//2+1),B-B//2,target_z["r1"]))
                                    methods = [
                                        ("direct-target",direct_rule(B,limit),target_capped),
                                        ("projected-target",proj_rule(B,bad,good),target_prob),
                                        ("projected-transfer",proj_rule(B,bad,good),src_prob),
                                        ("transfer-slack05",proj_rule(B,bad,good,SLACK),src_prob),
                                        ("transfer-check",guard_rule(B,bad,good),guard_prob),
                                    ]
                                    for name, rule, probs in methods:
                                        z = stat(rule,probs,rz,limit)
                                        for metric in ("safe","unsafe","undecided","correct","false_safe","false_unsafe"):
                                            z[metric] = min(1., max(0., z[metric]))  # roundoff only
                                        if name in ("direct-target","projected-target") or (name=="transfer-slack05" and gap <= SLACK-1e-10):
                                            assert max(z["false_safe"],z["false_unsafe"]) <= TAIL+1e-8
                                        results.append(dict(panel=panel,detector=detector,cutoff=cutoff,cap=cap,
                                            source=src,target=target_bin,target_risk=limit,budget=B,method=name,
                                            source_r1=risk1,target_r1=target_z["r1"],target_rk=rz,first_risk_gap=gap,
                                            target_ck=target_z["ck"],target_c1=target_z["c1"],
                                            projection_bad_lo=bad[0],projection_bad_hi=bad[1],**z))
    assert len(results)==12480, len(results)
    f = output/"shift-results.csv"
    with f.open("w",newline="") as stream:
        wr = csv.DictWriter(stream,fieldnames=list(results[0]),lineterminator="\n")
        wr.writeheader()
        wr.writerows(results)
    summary={}
    for panel in ("hash","task"):
        unsafe_cases = [z for z in results if z["truth"]=="unsafe" and z["panel"]==panel]
        summary[panel] = {}
        for method in ("direct-target","projected-target","projected-transfer","transfer-slack05","transfer-check"):
            sub=[z for z in unsafe_cases if z["method"]==method]
            summary[panel][method]=dict(unsafe_settings=len(sub),exceeded_nominal=sum(z["false_safe"]>TAIL+1e-10 for z in sub),
                                        worst=max(sub,key=lambda z:z["false_safe"]))
    (output/"shift-summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({p:{m:(z["unsafe_settings"],z["exceeded_nominal"],z["worst"]["false_safe"])
                  for m,z in ss.items()} for p,ss in summary.items()},indent=2))
if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("data",type=Path)
    a.add_argument("--out",type=Path,default=BASE/"out")
    args=a.parse_args()
    analyze(args.data,args.out)

