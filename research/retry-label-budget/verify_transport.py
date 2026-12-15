
"""Unlabelled rejection transport: reproduce the target delivery law before labeling."""
from fractions import Fraction as F
import csv,json,math
from pathlib import Path
from audit_label_budget import DETECTORS, CUTOFFS, CAPS
def one_case(scores,thr,k):
    N=len(scores); first=F(); final=F(); target_wrong=F(); thin=F();thin_wrong=F()
    for group in scores:
      M=[wrong for s,wrong in group if s<thr]
      n=len(group);m=len(M)
      p=F(m,n); c=1-F(math.comb(n-m,k),math.comb(n,k))
      first+=p/N;final+=c/N
      if m==0:continue
      a=c/(k*p)
      assert 0<=a<=1
      # Exact joint probability for each candidate: uniform among eligible given delivery.
      for wrong in M:
        emitted_first=F(1,N*n);emitted_cap=c/(N*m)
        assert k*emitted_first*a==emitted_cap
        thin+=emitted_first*a
        thin_wrong+=emitted_first*a*wrong
        target_wrong+=emitted_cap*wrong
    assert thin==final/k and thin_wrong/thin==target_wrong/final
    return dict(c1=float(first),cK=float(final),riskK=float(target_wrong/final),
      thinning_rate_among_first_deliveries=float(thin/first),first_deliveries_per_new_label=float(first/thin),
      raw_first_attempts_per_new_label=float(1/thin),exact_candidate_identity=True)
rows=[]
for name,f in DETECTORS:
    by={}
    with (Path('input')/f).open() as inp:
        for z in csv.DictReader(inp):
            by.setdefault(z['source_id'],[]).append((float(z['score']),int(z['halluc'])))
    for t in CUTOFFS:
        for k in CAPS:rows.append(dict(detector=name,cutoff=t,cap=k,**one_case(list(by.values()),t,k)))
Path('out/transport.json').write_text(json.dumps(rows,indent=2)+'\n')
for r in rows:
    if r['cap']==3 and r['cutoff']==.5:print(r)

