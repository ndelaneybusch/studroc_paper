import sys,pathlib; HERE=pathlib.Path(__file__).resolve().parent; sys.path[:0]=[str(HERE),str(HERE.parent)]
import sys; 
import numpy as np
from scipy.stats import norm
from path_tail_probe import *
from studroc_paper.methods.m3_band_rs import _m3_band_from_labels_rs
n0,n1,reps=map(int,sys.argv[1:4]); al=float(sys.argv[4]); zs=[float(z) for z in sys.argv[5:]]
tube=Tube(n0=n0,n1=n1,size=2500 if n0<=100 else 1500); rng=np.random.default_rng(4)
for nm,sh in shape_library(n0=n0).items():
    P=rank_paths(roc=sh.roc,n0=n0,n1=n1,reps=reps,rng=rng); A={}
    for p in P:
        lab=np.concatenate([np.r_[np.ones(s,int),0] for s in np.diff(p)])[:-1]
        def ar(l,u): return (u[1:]-l[:-1]).mean()
        _,l,u=_m3_band_from_labels_rs(lab,alpha=al); A.setdefault("m3",[]).append(ar(l,u))
        t=tube.tails(path=p)
        for z in zs: A.setdefault(z,[]).append(ar(*tube.edges(tails=t,level=norm.sf(z))))
        _,l2,u2=_m3_band_from_labels_rs(lab,alpha=al/2)
        L,U=tube.edges(tails=t,level=norm.sf(zs[-1])); A.setdefault("isect",[]).append(ar(np.maximum(L,l2),np.minimum(U,u2)))
    b=np.mean(A["m3"]); print(f"{n0}/{n1} a={al} {nm:17s} m3 {b:.4f} "+" ".join(f"{k}: {np.mean(v)/b:.3f}" for k,v in A.items() if k!="m3"),flush=True)
