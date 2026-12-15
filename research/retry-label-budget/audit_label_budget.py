
"""Exact equal-label-budget replay for first-acceptance audits."""
import argparse,csv,json,math
from collections import Counter
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.optimize import linprog
from scipy.stats import beta,binom

BASE=Path(__file__).resolve().parent
BUDGETS=(32,64,128,256)
TARGETS=(.10,.20)
TAIL=.025
GRID_N=128
CUTOFFS=(.30,.50,.70)
DETECTORS=(('LettuceDetect','scores.csv'),('MiniCheck','scores_minicheck.csv'))
CAPS=(2,3)

def g(n,m,k):
    return 1-math.comb(n-m,k)/math.comb(n,k)

def groups(path,cutoff):
    by={}
    for x in csv.DictReader(path.open(newline='',encoding='utf8')):
        by.setdefault(x['source_id'],[]).append((float(x['score'])<cutoff,int(x['halluc'])))
    assert len(by)==450 and sum(map(len,by.values()))==2675
    return [(1/len(by),len(ps),sum(v for v,e in ps),sum(v*e for v,e in ps)) for ps in by.values()]

def moments(rows,k):
    ds=[]; hist=Counter()
    for w,n,m,h in rows:
        assert 0<=h<=m<=n and w>=0 and k<=n
        f=g(n,m,k); hist[n]+=w
        ds.append((w*m/n,w*h/n,w*f,w*f*h/m if m else 0))
    c1,a,ck,wk=np.sum(ds,axis=0)
    assert abs(sum(hist.values())-1)<1e-10 and 0<c1<ck and -1e-12<=wk-a<=ck-c1+1e-12
    return dict(c1=float(c1),ck=float(ck),r1=float(a/c1),rk=float(wk/ck),
                late=float(np.clip((wk-a)/(ck-c1),0,1)),mix=float(c1/ck),hist=dict(hist))

def null_projection(z,k,target,unsafe):
    s=[(n,m,b) for n in sorted(z['hist']) for m in range(n+1) for b in (0,1)]
    H=np.array([[int(n==ii) for n,m,b in s] for ii in sorted(z['hist'])]+
               [[m/n for n,m,b in s],[g(n,m,k) for n,m,b in s]])
    obs=list(z['hist'][i] for i in sorted(z['hist']))+[z['c1'],z['ck']]
    cap=np.array([g(n,m,k)*b for n,m,b in s])
    one=np.array([m*b/n for n,m,b in s])
    # "unsafe=True" is the null R_K >= target. A rejected null supports safe.
    sign=-1 if unsafe else 1
    sol=[linprog(d*one,A_eq=H,b_eq=obs,A_ub=[sign*cap],b_ub=[sign*target*z['ck']],
       bounds=(0,None),method='highs') for d in (1,-1)]
    assert all(r.success for r in sol),[r.message for r in sol]
    lo,hi=[np.clip(one@r.x/z['c1'],0,1) for r in sol]
    return float(lo),float(hi)

def direct_rule(n,target):
    e=np.arange(n+1)
    return (binom.cdf(e,n,target)<=TAIL, binom.sf(e-1,n,target)<=TAIL)

def projection_rule(n,proj_bad,proj_good):
    x=np.arange(n+1)
    l=np.r_[0., beta.ppf(TAIL/2,x[1:],n-x[1:]+1)]
    u=np.r_[beta.ppf(1-TAIL/2,x[:-1]+1,n-x[:-1]),1.]
    # Tiny outward padding guards against a false separation due to LP rounding.
    return tuple((u<min(lo-1e-9,1))|(l>max(hi+1e-9,0)) for lo,hi in (proj_bad,proj_good))

@lru_cache(maxsize=256)
def strat_rule(n1,n2,w,target):
    if not (n1>0 and n2>0 and 0<w<1):raise ValueError()
    q=np.arange(n1+1); j=np.arange(n2+1)
    values=(w*q[:,None]/n1+(1-w)*j[None,:]/n2).ravel()
    # Merge numerically tied test statistics so each tail includes the entire tie.
    _,groups_=np.unique(np.round(values,13),return_inverse=True)
    cts=groups_.max()+1
    safe=np.zeros(cts);unsafe=np.zeros(cts)
    lower=max(0.,(target-(1-w))/w);upper=min(1.,target/w)
    grid=np.linspace(lower,upper,GRID_N+1)
    p2=np.clip((target-w*grid)/(1-w),0.,1.)
    pp1=binom.pmf(q[None,:],n1,grid[:,None])
    pp2=binom.pmf(j[None,:],n2,p2[:,None])
    for i in range(GRID_N):
        # Supremum bound by stochastic monotonicity over each nuisance bracket.
        low=np.bincount(groups_,weights=np.outer(pp1[i],pp2[i+1]).ravel(),minlength=cts)
        high=np.bincount(groups_,weights=np.outer(pp1[i+1],pp2[i]).ravel(),minlength=cts)
        safe=np.maximum(safe,np.cumsum(low))
        unsafe=np.maximum(unsafe,np.cumsum(high[::-1])[::-1])
    sh=(n1+1,n2+1)
    return (safe[groups_].reshape(sh)<=TAIL-1e-12,unsafe[groups_].reshape(sh)<=TAIL-1e-12)

def stat(rule,p,rk,t):
    safe,unsafe=rule
    assert not (safe&unsafe).any(), 'inconsistent decisions'
    s=float(p[safe].sum()); u=float(p[unsafe].sum())
    assert s+u<=1+1e-10
    truth='safe' if rk<t-1e-12 else ('unsafe' if rk>t+1e-12 else 'boundary')
    return {'truth':truth,'safe':s,'unsafe':u,'undecided':max(0.,1-s-u),
            'correct':s if truth=='safe' else (u if truth=='unsafe' else 0.),
            'false_safe':s if truth!='safe' else 0.,'false_unsafe':u if truth!='unsafe' else 0.}

def synthetic(certs):
    x=next(y for y in certs if y['detector']=='LettuceDetect' and y['threshold']==.5)
    for name,cert in zip(('Matched-moments-low','Matched-moments-high'),x['bounds']['(3,)']):
        from fractions import Fraction
        yield name,3,[(float(Fraction(w)),n,m,m*b) for (n,m,b),w in cert['primal']]
    # Hand-designed heterogeneous late-risk tests; not additional real data.
    yield 'Rare-and-riskier-late',3,[(.62,6,6,0),(.18,6,2,1),(.10,6,1,1),(.10,6,0,0)]
    yield 'Rare-and-cleaner-late',3,[(.38,6,6,0),(.18,6,6,5),(.38,6,1,0),(.06,6,0,0)]

def run(data,certs,output):
    results=[]; tables=[]
    scenarios=[(f'{name}@{cut:.2f}',k,'replay',groups(data/file,cut))
                for name,file in DETECTORS for cut in CUTOFFS for k in CAPS]
    scenarios += [(name,k,'synthetic',r) for name,k,r in synthetic(json.loads(certs.read_text()))]
    for name,k,kind,r in scenarios:
        z=moments(r,k); tables.append(dict(name=name,cap=k,kind=kind,**z))
        w=z['mix']
        for t in TARGETS:
            proj_bad=null_projection(z,k,t,True);proj_good=null_projection(z,k,t,False)
            assert (z['rk']<t-1e-9 or proj_bad[0]-1e-8<=z['r1']<=proj_bad[1]+1e-8)
            assert (z['rk']>t+1e-9 or proj_good[0]-1e-8<=z['r1']<=proj_good[1]+1e-8)
            for B in BUDGETS:
                x=np.arange(B+1)
                p1=binom.pmf(x,B,z['r1']);pk=binom.pmf(x,B,z['rk'])
                br=direct_rule(B,t)
                arms=[('direct-K',br,pk,B,0),('naive-first',br,p1,B,0),
                      ('projected-first',projection_rule(B,proj_bad,proj_good),p1,B,0)]
                for label,n1 in [('split-balanced',B//2),('split-proportional',max(1,min(B-1,round(B*w))))]:
                    n2=B-n1
                    probs=np.outer(binom.pmf(np.arange(n1+1),n1,z['r1']),binom.pmf(np.arange(n2+1),n2,z['late']))
                    arms.append((label,strat_rule(n1,n2,w,t),probs,n1,n2))
                for arm,rule,p,n1,n2 in arms:
                    out=stat(rule,p,z['rk'],t)
                    if arm!='naive-first':assert max(out['false_safe'],out['false_unsafe'])<=TAIL+1e-8,out
                    results.append(dict(name=name,cap=k,kind=kind,target=t,budget=B,arm=arm,r1=z['r1'],rk=z['rk'],
                       early_or_direct_labels=n1,late_labels=n2,projection_bad_lo=proj_bad[0],projection_bad_hi=proj_bad[1],
                       projection_good_lo=proj_good[0],projection_good_hi=proj_good[1],**out))
        print(name,k,kind,'R1',round(z['r1'],4),'Rk',round(z['rk'],4),flush=True)
    output.mkdir(parents=True,exist_ok=True)
    (output/'scenarios.json').write_text(json.dumps(tables,indent=2)+'\n')
    with (output/'label-budget.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n');writer.writeheader()
        writer.writerows(results)
    assert len(results)==640
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path,help='directory with pinned scores.csv and scores_minicheck.csv')
    p.add_argument('--certificates',type=Path,default=BASE/'exact-certificates.json')
    p.add_argument('--out',type=Path,default=BASE/'out')
    a=p.parse_args();run(a.data,a.certificates,a.out)

