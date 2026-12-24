"""MC chain certificate: max over lattice paths of P(union of box events), charging a box only if none of the previous m boxes failed."""
import sys,pathlib; HERE=pathlib.Path(__file__).resolve().parent; sys.path[:0]=[str(HERE),str(HERE.parent)]
import sys,math,time; import numpy as np
from scipy.special import betainc
from scipy.stats import norm,binom
from multiprocessing import Pool
def cuts(M,n): 
    r=math.log(4*n); return np.concatenate([[0],1/(1+np.exp(-np.linspace(-r,r,M-1))),[1]])
def infima(n,cut,N,rng):
    """z-scores of inf over each interval of P_t(I>=D(t)); shape N x M (float32)."""
    M=len(cut)-1; u=np.sort(rng.random((N,n)),1); k=np.arange(1,n+1); v=betainc(k,n+1-k,u)
    D=np.stack([(u<=c).sum(1) for c in cut[:-1]],1); T=binom.sf(np.arange(n+1)[None]-1,n,cut[:-1,None]); X=T[np.arange(M)[None],D].copy()
    b=np.minimum(np.searchsorted(cut,u.ravel(),side='right')-1,M-1); idx=np.repeat(np.arange(N),n)*M+b
    np.minimum.at(X.ravel() if False else (Xr:=X.reshape(-1)),idx,v.ravel()); return norm.isf(np.clip(Xr.reshape(N,M),1e-300,1)).astype(np.float32)
def both(n,cut,N,rng):
    # upper-type and lower-type infima must come from the SAME sample: reflect the sample
    M=len(cut)-1; u=np.sort(rng.random((N,n)),1); out=[]
    for w in (u,1-u[:,::-1]):
        k=np.arange(1,n+1); v=betainc(k,n+1-k,w); T=binom.sf(np.arange(n+1)[None]-1,n,cut[:-1,None]); D=np.stack([(w<=c).sum(1) for c in cut[:-1]],1)
        X=T[np.arange(M)[None],D].reshape(-1).copy(); b=np.minimum(np.searchsorted(cut,w.ravel(),side='right')-1,M-1); np.minimum.at(X,np.repeat(np.arange(N),n)*M+b,v.ravel()); out.append(X.reshape(N,M))
    z=[np.maximum(norm.isf(np.clip(x,1e-300,1)),0).astype(np.float32) for x in out]; return z[0],z[1][:,::-1]   # ge-type, le-type (indexed by original interval)
def job(a):
    n0,n1,M,N,seed,m,crit=a; rng=np.random.default_rng(seed); c0,c1=cuts(M,n0),cuts(M,n1)
    g0,l0=both(n0,c0,N,rng); g1,l1=both(n1,c1,N,rng); res=[]
    for kind,c in crit:
        E=np.empty((M,M,(N+7)//8),np.uint8)
        for i in range(M):
            for j in range(M):
                if kind=="prod": e=(norm.logsf(g0[:,i])+norm.logsf(l1[:,j])<norm.logsf(c))|(norm.logsf(l0[:,i])+norm.logsf(g1[:,j])<norm.logsf(c))
                else: q=kind; e=(g0[:,i]**q+l1[:,j]**q>c**q)|(l0[:,i]**q+g1[:,j]**q>c**q)
                E[i,j]=np.packbits(e)
        # keep only bytes with any event
        W=np.full((M,M,2**m),np.nan)
        def rec(i,j,un,d,h,b):
            if d==m or (i==0 and j==0):
                cnt=np.bitwise_count(E[b]&~un).sum()
                # fill all histories sharing this prefix
                W[b][h::2**d]=cnt; return
            for mv,(pi,pj) in enumerate(((i-1,j),(i,j-1))):
                if pi<0 or pj<0: continue
                rec(pi,pj,un|E[pi,pj],d+1,h+(mv<<d),b)
        zero=np.zeros((N+7)//8,np.uint8)
        for i in range(M):
            for j in range(M): rec(i,j,zero,0,0,(i,j))
        res.append(W)
    return np.array(res)
def dp(W,m):
    M=W.shape[0]; V=np.full((M,M,2**m),-np.inf); V[0,0,:]=W[0,0,0]; mask=2**m-1
    H=np.arange(2**m)
    for i in range(M):
        for j in range(M):
            if i==j==0: continue
            best=np.full(2**m,-np.inf)
            for mv,(pi,pj) in enumerate(((i-1,j),(i,j-1))):
                if pi<0 or pj<0: continue
                nh=((H<<1)&mask)|mv; np.maximum.at(best,nh,V[pi,pj])
            w=W[i,j]; V[i,j]=np.where(np.isfinite(best),best+np.nan_to_num(w,nan=1e18),-np.inf)
    return V[-1,-1].max()
if __name__=="__main__":
    n0,n1,M,N,m=map(int,sys.argv[1:6]); kind=sys.argv[6]; kind=kind if kind=="prod" else float(kind); cs=[float(x) for x in sys.argv[7:]]
    B=11; t=time.time(); per=N//B//8*8
    with Pool(B) as p: W=sum(p.imap_unordered(job,[(n0,n1,M,per,1000+s,m,[(kind,c) for c in cs]) for s in range(B)]))
    tot=per*B
    for c,w in zip(cs,W):
        for mm in (m,): print(f"{n0}/{n1} M={M} lookback={mm} {kind} c={c}: chain error {dp(w,mm)/tot:.4f}  (N={tot}, {time.time()-t:.0f}s)",flush=True)
