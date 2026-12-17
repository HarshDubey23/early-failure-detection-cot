
"""Assumption-light first-label baseline: nested delivery plus no error stability."""
import csv,json
from pathlib import Path
import numpy as np
from scipy.stats import binom,beta
from audit_label_budget import TAIL,stat

def run(out):
 rows=[]
 for tag,filename in [('','scenarios.json'),('fresh-','fresh-scenarios.json')]:
  sf=out/filename
  if not sf.exists():continue
  pool={(x['name'],str(x['cap'])):x for x in json.loads(sf.read_text())}
  for r in csv.DictReader((out/(tag+'label-budget.csv')).open()):
   if r['arm']!='projected-first':continue
   z=pool[r['name'],r['cap']];w=z['mix'];t=float(r['target']);n=int(r['budget']);e=np.arange(n+1)
   lo=np.r_[0.,beta.ppf(TAIL/2,e[1:],n-e[1:]+1)]
   hi=np.r_[beta.ppf(1-TAIL/2,e[:-1]+1,n-e[:-1]),1.]
   safe=(w*hi+1-w)<t-1e-12
   unsafe=(w*lo)>t+1e-12
   rr=stat((safe,unsafe),binom.pmf(e,n,z['r1']),z['rk'],t)
   assert rr['correct']<=float(r['correct'])+1e-8
   rows.append(dict(name=r['name'],cap=r['cap'],kind=r['kind'],target=t,budget=n,arm='nested-first',risk1=z['r1'],riskK=z['rk'],**rr))
 with (out/'nested-baseline.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
 for kind in ('replay','generated-panel'):
  for B in (64,128,256):
   s=[r['correct'] for r in rows if r['kind']==kind and r['target']==.20 and r['budget']==B]
   if s:print(kind,B,sum(s)/len(s))
if __name__=='__main__':run(Path('out'))

