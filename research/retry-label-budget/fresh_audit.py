
"""Evaluate the locked label-budget design on the independently generated pool."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.stats import binom
from audit_label_budget import (
    BUDGETS,TARGETS,CAPS,TAIL,moments,null_projection,direct_rule,projection_rule,strat_rule,stat,
)

def run(path,out):
    pool=[json.loads(z) for z in path.read_text().splitlines()]
    assert len(pool)==48==len({z['id'] for z in pool})
    assert all(len(x['candidates'])==4 for x in pool)
    scores=[z['score'] for x in pool for z in x['candidates'] if z['valid']]
    assert scores
    cuts=np.quantile(scores,[.25,.5,.75])
    results=[];scenarios=[]
    for quant,tau in zip(('q25','q50','q75'),cuts):
      groups=[]
      for x in pool:
        accepted=[z for z in x['candidates'] if z['valid'] and z['score']>=tau]
        groups.append((1/len(pool),4,len(accepted),sum(z['wrong'] for z in accepted)))
      for k in CAPS:
        z=moments(groups,k);w=z['mix'];name=f'Qwen1.5B-SQuAD-{quant}'
        print(name,k,{key:round(z[key],4) for key in ('r1','rk','c1','ck','late')},flush=True)
        scenarios.append(dict(name=name,cap=k,score_threshold=float(tau),**z))
        for t in TARGETS:
          p0=null_projection(z,k,t,True);p1=null_projection(z,k,t,False)
          for B in BUDGETS:
            direct=direct_rule(B,t)
            f=binom.pmf(np.arange(B+1),B,z['r1'])
            rules=[('direct-K',direct,binom.pmf(np.arange(B+1),B,z['rk']),B,0),
              ('naive-first',direct,f,B,0),('projected-first',projection_rule(B,p0,p1),f,B,0)]
            for arm,n1 in [('split-balanced',B//2),('split-proportional',max(1,min(B-1,round(B*w))))]:
              n2=B-n1
              pm=np.outer(binom.pmf(np.arange(n1+1),n1,z['r1']),binom.pmf(np.arange(n2+1),n2,z['late']))
              rules.append((arm,strat_rule(n1,n2,w,t),pm,n1,n2))
            for arm,rule,pr,n1,n2 in rules:
              row=stat(rule,pr,z['rk'],t)
              if arm!='naive-first':assert max(row['false_safe'],row['false_unsafe'])<=TAIL+1e-8
              results.append(dict(name=name,cap=k,kind='generated-panel',target=t,budget=B,arm=arm,r1=z['r1'],rk=z['rk'],
                early_or_direct_labels=n1,late_labels=n2,projection_bad_lo=p0[0],projection_bad_hi=p0[1],
                projection_good_lo=p1[0],projection_good_hi=p1[1],**row))
    assert len(results)==240
    out.mkdir(parents=True,exist_ok=True)
    with (out/'fresh-label-budget.csv').open('w',newline='') as f:
      wr=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n');wr.writeheader();wr.writerows(results)
    (out/'fresh-scenarios.json').write_text(json.dumps(scenarios,indent=2)+'\n')
if __name__=='__main__':
  p=argparse.ArgumentParser()
  p.add_argument('pool',type=Path)
  p.add_argument('--out',type=Path,default=Path('out'))
  a=p.parse_args();run(a.pool,a.out)

