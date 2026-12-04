
import csv, json, unittest
from pathlib import Path
import numpy as np
from scipy.stats import binom
from audit_label_budget import g,moments,synthetic,null_projection,strat_rule,TAIL,stat
P=Path(__file__).parent
class AuditTests(unittest.TestCase):
 def test_hypergeom_ordering(self):
    import itertools
    for n in (4,5,6):
      for m in range(n+1):
        for k in (2,3):
          chains=list(itertools.permutations(range(n),k))
          self.assertAlmostEqual(g(n,m,k),sum(any(j<m for j in c) for c in chains)/len(chains))
 def test_indistinguishable_pair(self):
    worlds=list(synthetic(json.loads((P/'exact-certificates.json').read_text())))
    low=moments(worlds[0][2],3); high=moments(worlds[1][2],3)
    for c in ('r1','c1','ck','mix'):self.assertAlmostEqual(low[c],high[c])
    self.assertLess(low['rk'],.2);self.assertGreater(high['rk'],.2)
    lo,hi=null_projection(high,3,.2,True)
    self.assertLessEqual(lo-1e-9,low['r1']); self.assertGreaterEqual(hi+1e-9,low['r1'])
 def test_strat_type1_boundary(self):
    for w in (.28,.55,.81):
      for t in (.10,.20,.45):
        n1,n2=11,19
        rr=strat_rule(n1,n2,w,t)
        lo,hi=max(0.,(t-(1-w))/w),min(1.,t/w)
        for p1 in np.linspace(lo,hi,1001):
          p2=np.clip((t-w*p1)/(1-w),0,1)
          joint=np.outer(binom.pmf(np.arange(n1+1),n1,p1),binom.pmf(np.arange(n2+1),n2,p2))
          row=stat(rr,joint,t,t)
          self.assertLessEqual(row['false_safe'],TAIL+5e-12)
          self.assertLessEqual(row['false_unsafe'],TAIL+5e-12)
 def test_outputs_normalize(self):
    for f,n in [('label-budget.csv',640),('fresh-label-budget.csv',240)]:
      p=P/'out'/f
      if not p.exists():continue
      with p.open() as fh: rows=list(csv.DictReader(fh))
      self.assertEqual(len(rows),n)
      for x in rows:
       self.assertAlmostEqual(sum(float(x[z]) for z in ('safe','unsafe','undecided')),1.)
       self.assertEqual(int(x['early_or_direct_labels'])+int(x['late_labels']),int(x['budget']))
       if x['arm']!='naive-first':
        self.assertLessEqual(max(float(x['false_safe']),float(x['false_unsafe'])),TAIL+1e-8)
if __name__=='__main__':unittest.main()

