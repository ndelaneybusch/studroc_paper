"""(a) product statistic along fixed curves r=expit(logit t + c): critical z and disc c. (b) can smooth data exclude staircases?"""
import sys,pathlib; HERE=pathlib.Path(__file__).resolve().parent; sys.path[:0]=[str(HERE),str(HERE.parent)]
import sys; 
import numpy as np
from scipy.stats import norm,binom
from path_tail_probe import *
n,N=int(sys.argv[1]),int(sys.argv[2]); rng=np.random.default_rng(3)
if sys.argv[3]=="a":
    for K in (20,60,240):
      s=np.linspace(-np.log(8*n),np.log(8*n),K); t=1/(1+np.exp(-s)); out=[]
      lo=binom.cdf(np.arange(n+1)[None],n,t[:,None]); up=binom.sf(np.arange(n+1)[None]-1,n,t[:,None]); mp=np.empty(N);md=np.empty(N);k=np.arange(K)
      for a in range(N):
        D=np.searchsorted(np.sort(rng.random(n)),t,side='right');E=np.searchsorted(np.sort(rng.random(n)),t,side='right')
        x,y,x2,y2=up[k,D],lo[k,E],lo[k,D],up[k,E]
        mp[a]=min((x*y).min(),(x2*y2).min()); zx,zy,z2,z3=[np.maximum(norm.isf(v),0) for v in (x,y,x2,y2)]
        md[a]=max(np.hypot(zx,zy).max(),np.hypot(z2,z3).max())
      print(f"{n}: curve identity on {K} points: product critical z {norm.isf(np.quantile(mp,.05)):.3f}  disc c {np.quantile(md,.95):.3f}",flush=True)
else:
    D=Shape(roc=lambda t:np.asarray(t,float)); P=rank_paths(roc=D.roc,n0=n,n1=n,reps=N,rng=rng)
    td=simulate_statistic(shape=D,n0=n,n1=n,reps=N,seed=9); ld=np.quantile(td,.05)
    for m in (5,8,12,16,20,30):
        for kind in ("logit","equal"):
            st=np.linspace(0,1,m+2)[1:-1] if kind=="equal" else 1/(1+np.exp(-np.linspace(-np.log(n),np.log(n),m)))
            # centred staircase: jump at st_k to the midpoint of st_k and st_{k+1} in logit so that it straddles the diagonal
            L=np.log(st/(1-st)); mid=1/(1+np.exp(-(L[:-1]+L[1:])/2)); t=st[:-1] if False else st
            lev=np.concatenate([mid,[1/(1+np.exp(-(L[-1]+(L[-1]-L[-2])/2)))]]); ext=np.concatenate([[0.],lev])
            sh=Shape(roc=lambda q,s=st,e=ext:np.where(np.asarray(q)>=1,1.,e[np.searchsorted(s,q,side='right')]),jumps=tuple((st[k],ext[k],ext[k+1]) for k in range(m)))
            pts=np.array([[a,v] for a,b,c in sh.jumps for v in (b,c)]); own=path_tail_statistic(paths=rank_paths(roc=sh.roc,n0=n,n1=n,reps=N,rng=rng),points=pts,n0=n,n1=n); c=np.quantile(own,.05)
            T=path_tail_statistic(paths=P,points=pts,n0=n,n1=n)
            print(f"{n}: straddling {kind} staircase m={m}: own critical z {norm.isf(c):.2f}; under a DIAGONAL truth it passes its own 5% test {np.mean(T>=c):.3f}; lies in diagonal-level band {np.mean(T>=ld):.3f}",flush=True)
