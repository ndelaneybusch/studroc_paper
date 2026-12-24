import sys,pathlib; HERE=pathlib.Path(__file__).resolve().parent; sys.path[:0]=[str(HERE),str(HERE.parent)]
import sys; 
from region_band import *; from path_tail_probe import *
from studroc_paper.methods.m3_band_rs import _m3_band_from_labels_rs
n0,n1,reps,al=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); cs=[tuple(float(v) for v in a.split(":")) for a in sys.argv[5:]]
B={q:RBand(n0,n1,region(c,c,q),c) for q,c in cs}; g=np.arange(n0+1)/n0; rng=np.random.default_rng(4)
for nm,sh in shape_library(n0=n0).items():
    P=rank_paths(roc=sh.roc,n0=n0,n1=n1,reps=reps,rng=rng); A={};C={}; r=sh.roc(g)
    for p in P:
        lab=np.concatenate([np.r_[np.ones(s,int),0] for s in np.diff(p)])[:-1]
        E={"m3":_m3_band_from_labels_rs(lab,alpha=al)[1:]}|{q:b(p) for q,b in B.items()}
        for k,(l,u) in E.items(): A.setdefault(k,[]).append((u[1:]-l[:-1]).mean()); C.setdefault(k,[]).append(not((r>u+1e-12)|(r<l-1e-12)).any())
    b=np.mean(A["m3"]); print(f"{n0}/{n1} a={al} {nm:17s} m3 {b:.4f} ({np.mean(C['m3']):.4f}) "+" ".join(f"q{k}: {np.mean(A[k])/b:.3f} ({np.mean(C[k]):.4f})" for k in A if k!="m3"),flush=True)
