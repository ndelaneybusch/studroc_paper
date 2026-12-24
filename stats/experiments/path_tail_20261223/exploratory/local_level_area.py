import sys,pathlib; HERE=pathlib.Path(__file__).resolve().parent; sys.path[:0]=[str(HERE),str(HERE.parent)]
import sys; zA,zH,zAd,zHd=map(float,sys.argv[6:10]); sys.argv=sys.argv[:6]
from local_level import *
from concurrent.futures import ThreadPoolExecutor
from studroc_paper.methods.m3_band_rs import _m3_band_from_labels_rs
tb=Tube(n0=n0,n1=n1,size=300 if n0<100 else 200); G=len(tb.grid); 
def levels(betas):
    out=np.zeros((len(betas),2,G,len(tb.r)))
    def row(i):
        for j,r in enumerate(tb.r):
            for d,(b_,p_) in enumerate(B(tb.grid[i],r)):
                out[:,d,i,j]=b_[np.minimum(np.searchsorted(p_,np.array(betas)-1e-12),len(b_)-1)]
    with ThreadPoolExecutor(9) as ex: list(ex.map(row,range(G)))
    return out
from concurrent.futures import ThreadPoolExecutor as _T
TW,TD=levels([norm.sf(zH),norm.sf(zHd)]); last=len(tb.r)-1
def hb(tl,T):
    au=tl[0]>=T[0]-1e-12; al_=tl[1]>=T[1]-1e-12     # outer hull of accepted sets, rounded outward
    u=last-np.argmax(au[:,::-1],1); l=np.argmax(al_,1); u=np.minimum(u+1,last); l=np.maximum(l-1,0)
    u=np.minimum.accumulate(u[::-1])[::-1] if False else np.maximum.accumulate(u); l=np.minimum.accumulate(l[::-1])[::-1]
    return tb.r[l],tb.r[u]
ar=lambda b:(b[1][1:]-b[0][:-1]).mean()
for nm in ("diagonal","binormal .8","binormal .95","binormal .99","hetero sd 3, .8","t2 .95","t2 .99","one step","12 logit steps"):
    P=rank_paths(roc=lib[nm].roc,n0=n0,n1=n1,reps=reps,rng=np.random.default_rng(8)); A=[]
    for p in P:
        lab=np.concatenate([np.r_[np.ones(s,int),0] for s in np.diff(p)])[:-1]; tl=tb.tails(path=p)
        A.append([ar(_m3_band_from_labels_rs(lab,alpha=al)[1:]),ar(tb.edges(tails=tl,level=norm.sf(zA))),ar(hb(tl,TW)),ar(tb.edges(tails=tl,level=norm.sf(zAd))),ar(hb(tl,TD))])
    a=np.mean(A,0); print(f"{n0}/{n1} {nm:16s} M3 {a[0]:.4f} | worst-calibrated: common {a[1]/a[0]:.3f}  H {a[2]/a[0]:.3f}  ratio {a[2]/a[1]:.3f} | diagonal-calibrated: common {a[3]/a[0]:.3f} H {a[4]/a[0]:.3f} ratio {a[4]/a[3]:.3f}",flush=True)
