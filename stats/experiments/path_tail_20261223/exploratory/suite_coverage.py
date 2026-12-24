"""Path-tail at the diagonal level on the main suite's DGPs: one dataset per LHS point."""
import sys,pathlib; HERE=pathlib.Path(__file__).resolve().parent; sys.path[:0]=[str(HERE),str(HERE.parent)]
import sys,time,json,warnings; warnings.filterwarnings("ignore")
sys.path[:0]=[str(HERE.parents[3]/'scripts')]
import numpy as np
from multiprocessing import get_context
Pool=get_context("spawn").Pool
from scipy.stats import norm
import run_simulation as rs
from path_tail_probe import path_tail_statistic,simulate_statistic,Shape,Tube
AL=(.05,.2,.5); DG=("binormal","logitnormal","hetero_gaussian","beta_opposing","student_t","bimodal_negative","weibull")
import os; HS=bool(os.environ.get("HS"))
from scipy.stats import binom
def hB(t,r,n0,n1):
    f=binom.pmf(np.arange(n0+1),n0,t);h=binom.pmf(np.arange(n1+1),n1,r);Fl=np.concatenate([[0],np.cumsum(f)]);cj=np.cumsum(h);sj=np.cumsum(h[::-1])[::-1];d=np.arange(n0+1)
    U=Fl[d][:,None]*h[0]+np.where(d<n0,Fl[n0]-Fl[d],0)[:,None]*cj[None]+f[n0]; L=f[0]+np.where(d>=1,Fl[d+1]-f[0],0)[:,None]*sj[None]+(1-Fl[d+1])[:,None]*h[n1]
    return U,L,np.outer(f,h),f,cj,sj
def hval(p,X,n0,n1):
    m=9.
    for t,r in X:
        U,L,Q,f,cj,sj=hB(t,r,n0,n1); m=min(m,Q[U<=f@cj[p[1:]]+1e-12].sum(),Q[L<=f@sj[p[:-1]]+1e-12].sum())
    return m
def hlev(a):
    n0,n1,s=a; from path_tail_probe import rank_paths; D=lambda t:np.asarray(t,float); P=rank_paths(roc=D,n0=n0,n1=n1,reps=600,rng=np.random.default_rng(50+s)); X=pts(D,n0,n1,40); return [hval(q,X,n0,n1) for q in P]
def level(a):
    n0,n1=a; return a,np.quantile(np.concatenate([simulate_statistic(shape=Shape(roc=lambda t:np.asarray(t,float)),n0=n0,n1=n1,reps=1500,seed=s) for s in range(1)]),AL)
def pts(R,n0,n1,K=70):
    s=np.log(200*n0); lt=1/(1+np.exp(-np.linspace(-s,s,K))); f=np.unique(np.concatenate([1/(1+np.exp(-np.linspace(-20,20,3000))),np.linspace(0,1,1001)])); fr=np.maximum.accumulate(np.clip(R(f),0,1))
    s=np.log(200*n1); lr=1/(1+np.exp(-np.linspace(-s,s,K))); t=np.unique(np.concatenate([[0],lt,f[np.searchsorted(fr,lr).clip(0,len(f)-1)],np.linspace(0,1,60)])); t=t[t<1]; return np.column_stack([t,np.clip(R(t),0,1)])
def cell(a):
    dg,n0,n1,nl,lev,seed,area=a; rng=np.random.default_rng(seed); spec=rs.get_dgp_specs(); key=dg if dg in spec else [k for k in spec if k.startswith(dg[:4])][0]
    d=rs.design_dgp(dgp_type=key,dgp_spec=spec[key],n_lhs=nl,rng=rng); T=np.empty(d.n_lhs); H=np.full(d.n_lhs,np.nan); ar=[]; auc=d.lhs_params["auc"]; tb=Tube(n0=n0,n1=n1,size=500) if area else None
    for i in range(d.n_lhs):
        g=spec[key]["make_dgp"](**d.constructor_params(i)); pos,neg=g.sample(n1,n0,rng); R=lambda t:g.get_true_roc(np.asarray(t,float))
        sp=np.sort(pos); p=np.concatenate([[0],n1-np.searchsorted(sp,np.sort(neg)[::-1],side='left'),[n1]])
        if HS: H[i]=hval(p,pts(R,n0,n1,40),n0,n1)
        T[i]=path_tail_statistic(paths=p[None],points=pts(R,n0,n1),n0=n0,n1=n1)[0]
        if area and i<area:
            tl=tb.tails(path=p); ar.append([np.trapezoid(u-l,tb.grid) for l,u in (tb.edges(tails=tl,level=e) for e in lev)])
    return key,n0,n1,d.n_lhs,T,auc,(np.mean(ar,0) if area else None),d.lhs_params,H
if __name__=="__main__":
    t0=time.time(); cells=[tuple(map(int,c.split("/"))) for c in sys.argv[2:]]; nl=int(sys.argv[1]); import os; NA=int(os.environ.get("NA","20"))
    with Pool(13) as p:
        LV=dict(p.map(level,cells)); print({k:np.round(norm.isf(v),2).tolist() for k,v in LV.items()},round(time.time()-t0),"s",flush=True)
        HL={c:np.quantile(np.concatenate(p.map(hlev,[(*c,s) for s in range(12)])),AL) for c in cells} if HS else {}; print({k:np.round(norm.isf(v),2).tolist() for k,v in HL.items()},flush=True)
        out=p.map(cell,[(d,*c,nl//4,LV[c],100*k+i*7+c[0],NA) for c in cells for i,d in enumerate(DG) for k in range(4)],chunksize=1)
    import pickle; pickle.dump((LV,out),open(str(HERE)+'/suite_'+"_".join(c.replace('/','x') for c in sys.argv[2:])+'.pkl','wb'))
    for c in cells:
        for d in DG:
            o=[x for x in out if x[1:3]==c and x[0][:4]==d[:4]]; T=np.concatenate([x[4] for x in o]); A=np.mean([x[6] for x in o],0); auc=np.concatenate([x[5] for x in o]); L=LV[c]
            hi=auc>.95; print(f"{c} {o[0][0]:17s} n={len(T)} cov "+"/".join(f"{np.mean(T>=l):.3f}" for l in L)+f"  AUC>.95: "+"/".join(f"{np.mean(T[hi]>=l):.3f}" for l in L)+(" | H cov "+"/".join(f"{np.mean(np.concatenate([x[8] for x in o])>=l):.3f}" for l in HL[c])+"  AUC>.95: "+"/".join(f"{np.mean(np.concatenate([x[8] for x in o])[hi]>=l):.3f}" for l in HL[c]) if HS else f"  area {np.round(A,4)}"),flush=True)
    print(round(time.time()-t0),"s")
