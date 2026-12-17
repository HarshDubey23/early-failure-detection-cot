
"""Verify each null-projection endpoint with rational primal and dual witnesses.

SciPy/HiGHS only proposes candidate witnesses. All feasibility, strong-duality,
and optimum checks use Fraction. --verify independently checks a saved
certificate against the supplied experiment inputs without calling a solver.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction as F
import json
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

BASE = Path(__file__).resolve().parent
TARGETS = (F(1, 10), F(1, 5))


def g(n, m, k):
    return 1 - F(comb(n-m, k), comb(n, k))


def archival_rows(path, cutoff):
    src = defaultdict(list)
    with path.open(newline="", encoding="utf8") as f:
        for row in csv.DictReader(f):
            src[row["source_id"]].append((float(row["score"]) < cutoff, int(row["halluc"])))
    assert len(src) == 450 and sum(map(len, src.values())) == 2675
    return [(F(1, len(src)), len(v), sum(a for a, _ in v), sum(a*b for a,b in v))
            for v in src.values()]


def scenarios(data, certs, fresh):
    for detector, file_name in (("LettuceDetect", "scores.csv"), ("MiniCheck", "scores_minicheck.csv")):
        for cutoff in (0.30, 0.50, 0.70):
            rows = archival_rows(data/file_name, cutoff)
            for cap in (2, 3):
                yield f"{detector}@{cutoff:.2f}", cap, rows
    target = next(q for q in json.loads(certs.read_text())
                  if q["detector"] == "LettuceDetect" and q["threshold"] == 0.5)
    for name, w in zip(("Matched-moments-low", "Matched-moments-high"), target["bounds"]["(3,)"], strict=True):
        yield name, 3, [(F(weight), n, m, m*b) for (n,m,b),weight in w["primal"]]
    yield "Rare-and-riskier-late", 3, [(F(62,100),6,6,0), (F(18,100),6,2,1),
                                      (F(1,10),6,1,1), (F(1,10),6,0,0)]
    yield "Rare-and-cleaner-late", 3, [(F(38,100),6,6,0), (F(18,100),6,6,5),
                                       (F(38,100),6,1,0), (F(6,100),6,0,0)]
    if fresh and fresh.exists():
        panel = [json.loads(x) for x in fresh.read_text().splitlines()]
        assert len(panel) == len({x["id"] for x in panel}) == 48
        assert all(len(x["candidates"]) == 4 for x in panel)
        scores = [a["score"] for x in panel for a in x["candidates"] if a["valid"]]
        for label, tau in zip(("q25", "q50", "q75"), np.quantile(scores, [.25,.5,.75]), strict=True):
            rows = []
            for x in panel:
                accepted = [a for a in x["candidates"] if a["valid"] and a["score"] >= tau]
                rows.append((F(1,48),4,len(accepted),sum(a["wrong"] for a in accepted)))
            for cap in (2,3):
                yield f"Qwen1.5B-SQuAD-{label}", cap, rows


def model(rows, k, target, null, sense):
    hist = Counter()
    for w, n, m, h in rows:
        hist[n] += w
    assert sum(hist.values()) == 1
    c1 = sum(w*F(m,n) for w,n,m,h in rows)
    ck = sum(w*g(n,m,k) for w,n,m,h in rows)
    states = [(n,m,b) for n in sorted(hist) for m in range(n+1) for b in (0,1)]
    eq = [[F(n==i) for n,m,b in states] for i in sorted(hist)]
    eq += [[F(m,n) for n,m,b in states], [g(n,m,k) for n,m,b in states]]
    rhs = [hist[i] for i in sorted(hist)] + [c1,ck]
    sign = -1 if null == "bad" else 1
    inequality = [sign*g(n,m,k)*b for n,m,b in states]
    ineq_rhs = sign*target*ck
    objective = [sense*F(m*b,n) for n,m,b in states]
    return states, eq, rhs, inequality, ineq_rhs, objective, c1


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def verify(model_, certificate, sense):
    states, eq, rhs, ineq, d, objective, c1 = model_
    support = certificate["primal"]
    xdict = {int(i): F(w) for i,w in support}
    x = [xdict.get(i,F(0)) for i in range(len(states))]
    y = list(map(F, certificate["equality_dual"]))
    z = F(certificate["inequality_dual"])
    assert len(xdict) == len(support) and all(0 <= i < len(x) for i in xdict)
    assert all(v >= 0 for v in x)
    assert all(dot(row,x) == b for row,b in zip(eq,rhs,strict=True))
    assert dot(ineq,x) <= d
    assert z <= 0 and len(y) == len(rhs)
    assert all(dot(y,col)+z*a <= c for col,a,c in zip(zip(*eq,strict=True),ineq,objective,strict=True))
    val = dot(objective,x)
    assert val == dot(y,rhs)+z*d
    endpoint = sense*val/c1
    assert F(certificate["endpoint"]) == endpoint
    return endpoint


def certify(model_, sense):
    _, eq, rhs, ineq, d, objective, c1 = model_
    flt = lambda v: np.asarray(v,dtype=float)
    res = linprog(flt(objective), A_ub=flt([ineq]), b_ub=flt([d]),
                  A_eq=flt(eq), b_eq=flt(rhs), bounds=(0,None), method="highs")
    assert res.success, res.message
    for denom in (10**3,10**4,10**5,10**6,10**7,10**8):
        rat = lambda x: F(float(x)).limit_denominator(denom)
        x = list(map(rat,res.x))
        y = list(map(rat,res.eqlin.marginals))
        z = rat(res.ineqlin.marginals[0])
        out = {"endpoint": str(sense*dot(objective,x)/c1),
               "primal": [[i,str(w)] for i,w in enumerate(x) if w],
               "equality_dual": list(map(str,y)), "inequality_dual": str(z)}
        try:
            verify(model_,out,sense)
            return out
        except AssertionError:
            pass
    raise AssertionError("Unable to rationally reconstruct valid primal/dual witnesses")


def published_rows(path, fresh):
    result = {}
    for file_name in ("label-budget.csv", "fresh-label-budget.csv") if fresh else ("label-budget.csv",):
        with (path/file_name).open(newline="",encoding="utf8") as f:
            for row in csv.DictReader(f):
                key = (row["name"],int(row["cap"]),F(row["target"]))
                endpoints = tuple(float(row["projection_"+n+"_"+d]) for n in ("bad","good") for d in ("lo","hi"))
                assert key not in result or endpoints == result[key]
                result[key] = endpoints
    return result


def main():
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--data",type=Path,default=BASE/"input")
    pa.add_argument("--fresh",type=Path,default=BASE/"fresh"/"fresh-results.jsonl")
    pa.add_argument("--witness",type=Path,default=BASE/"exact-certificates.json")
    pa.add_argument("--results",type=Path,default=BASE/"out")
    pa.add_argument("--certificate",type=Path,default=BASE/"out"/"projection-certificates.json")
    pa.add_argument("--verify",action="store_true",help="Do not optimize; only verify saved certificates")
    a = pa.parse_args()
    scenario_rows = {(name,cap):rows for name,cap,rows in scenarios(a.data,a.witness,a.fresh)}
    targets = published_rows(a.results, len(scenario_rows) > 16)
    assert len(targets) == len(scenario_rows)*len(TARGETS)
    seen = 0
    out = []
    previous = json.loads(a.certificate.read_text())["certificates"] if a.verify else None
    max_diff = 0.
    for (name,k), rows in scenario_rows.items():
        for t in TARGETS:
            for i,(null,sense) in enumerate((("bad",1),("bad",-1),("good",1),("good",-1))):
                identity = {"name":name,"cap":k,"target":str(t),"null":null,"endpoint_type":"lo" if sense==1 else "hi"}
                mdl = model(rows,k,t,null,sense)
                cert = previous[seen] if a.verify else {**identity,**certify(mdl,sense)}
                assert all(cert[key]==value for key,value in identity.items())
                exact = verify(mdl,cert,sense)
                diff = abs(float(exact)-targets[name,k,t][i])
                assert diff <= 1e-9, (identity,diff)
                max_diff = max(max_diff,diff)
                out.append(cert)
                seen += 1
    if a.verify:
        assert seen == len(previous)
    else:
        a.certificate.write_text(json.dumps({"schema_version":1,"certificate_count":seen,
                                             "max_absolute_csv_discrepancy":max_diff,
                                             "certificates":out},indent=2)+"\n",encoding="utf8")
    print(f"Verified {seen} exact rational primal-dual endpoints across {len(scenario_rows)} scenarios; "
          f"max published endpoint discrepancy {max_diff:.3g}.")


if __name__ == "__main__":
    main()

