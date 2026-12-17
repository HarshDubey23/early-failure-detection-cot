
import csv,json,statistics
from pathlib import Path
import numpy as np
files=['label-budget.csv','fresh-label-budget.csv']
rows=sum([list(csv.DictReader((Path('out')/f).open())) for f in files if (Path('out')/f).exists()],[])
arms=['direct-K','projected-first','split-proportional','split-balanced','naive-first']
def filt(**kw):return [r for r in rows if all(r[k]==str(v) for k,v in kw.items())]
def mean(**kw):return statistics.mean(float(x['correct']) for x in filt(**kw))
out={}
for kind in ('replay','synthetic','generated-panel'):
 if not filt(kind=kind):continue
 sub={}
 for t in (.1,.2):
  sub[str(t)]={str(B):{a:mean(kind=kind,target=t,budget=B,arm=a) for a in arms} for B in (32,64,128,256)}
 out[kind]=sub
for kind in ('replay','generated-panel'):
 sel=filt(kind=kind)
 if not sel:continue
 keys=[(x['name'],x['cap'],x['target'],x['budget']) for x in sel if x['arm']=='direct-K']
 lookup={(x['name'],x['cap'],x['target'],x['budget'],x['arm']):float(x['correct']) for x in sel}
 out[kind]['wins_with_0.1pp_margin']={}
 for a in arms:
  diff=[lookup[k+(a,)]-lookup[k+('direct-K',)] for k in keys]
  out[kind]['wins_with_0.1pp_margin'][a]=[sum(d>.001 for d in diff),sum(d<-.001 for d in diff),len(diff)]
out['case_max_false_safe']={arm:max(filt(arm=arm),key=lambda r:float(r['false_safe'])) for arm in arms}
Path('out/summary.json').write_text(json.dumps(out,indent=2)+'\n')
for kind in ('replay','generated-panel'):
 if kind in out:
  print(kind,'20%')
  for B,v in out[kind]['0.2'].items():print(B,{k:round(x,4) for k,x in v.items()})
  print('wins',out[kind]['wins_with_0.1pp_margin'])
print('maximum false safe', {k:(v['name'],v['cap'],v['target'],v['budget'],round(float(v['false_safe']),4)) for k,v in out['case_max_false_safe'].items()})

