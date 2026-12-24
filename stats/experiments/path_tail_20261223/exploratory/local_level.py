"""Position-dependent level: H = P_{t,r}(B <= A), sharp pointwise null. Compare common-A and common-H calibration."""
import sys,pathlib; HERE=pathlib.Path(__file__).resolve().parent; sys.path[:0]=[str(HERE),str(HERE.parent)]
import sys,json; 
import numpy as np
from scipy.stats import binom,norm
from path_tail_probe import *
n0,n1,reps,al,mode=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),sys.argv[5]
def B(t,r):
    f=binom.pmf(np.arange(n0+1),n0,t);h=binom.pmf(np.arange(n1+1),n1,r); Fl=np.concatenate([[0],np.cumsum(f)])  # Fl[d]=P(I<d)
    cj=np.cumsum(h); sj=np.cumsum(h[::-1])[::-1]; d=np.arange(n0+1)
    U=Fl[d][:,None]*h[0]+np.where(d<n0,Fl[n0]-Fl[d],0)[:,None]*cj[None]+f[n0]*(1)
    Lw=f[0]+np.where(d>=1,Fl[d+1]-f[0],0)[:,None]*sj[None]+(1-Fl[d+1])[:,None]*h[n1]
    P=np.outer(f,h).ravel(); out=[]
    for M in (U,Lw):
        o=np.argsort(M.ravel()); out.append((M.ravel()[o],np.cumsum(P[o])))
    return out
def stats(sh,seed,reps=reps):
    P=rank_paths(roc=sh.roc,n0=n0,n1=n1,reps=reps,rng=np.random.default_rng(seed)); X=check_points(shape=sh,n0=n0,n1=n1,size=60)
    w=binom.pmf(np.arange(n0+1)[None],n0,X[:,:1]); c=np.arange(n1+1)[None]; lo=binom.cdf(c,n1,X[:,1:]); up=binom.sf(c-1,n1,X[:,1:]); a=np.full(reps,9.);h=np.full(reps,9.)
    for k,(t,r) in enumerate(X):
        AU=lo[k][P[:,1:]]@w[k]; AL=up[k][P[:,:-1]]@w[k]; a=np.minimum(a,np.minimum(AU,AL)); (bu,pu),(bl,pl)=B(t,r)
        for A,b,p in ((AU,bu,pu),(AL,bl,pl)):
            i=np.searchsorted(b,A+1e-12,side='right'); h=np.minimum(h,np.where(i>0,p[np.maximum(i-1,0)],0))
    return a,h
import math
lib=shape_library(n0=n0)
def st(j,h):
    j,h=np.array(j),np.array(h); e=np.r_[0,h]; return Shape(roc=lambda t:np.where(np.asarray(t)>=1,1.,e[np.searchsorted(j,t,side='right')]),jumps=tuple((j[k],e[k],e[k+1]) for k in range(len(j))))
for l in open(HERE.parent/'worst_staircases.jsonl'):
    d=json.loads(l)
    if d["n0"]==n0 and d["n1"]==n1: lib[f"worst{d['steps']}_{d['alpha']}"]=st(d["jumps"],d["heights"])
for m in (4,6,9): x=1/(1+np.exp(-np.linspace(-np.log(n0),np.log(n0),m))); lib[f"logit{m}"]=staircase(steps=x)
if __name__=="__main__" and mode=="crit":
    for nm in (sys.argv[6].split(";") if len(sys.argv)>6 else lib):
        a,h=stats(lib[nm],3); print(f"{n0}/{n1} {nm:17s} A z {norm.isf(np.quantile(a,al)):.2f}   H z {norm.isf(np.quantile(h,al)):.2f}",flush=True)
