"""Local chain certificate for region compositions; exploratory."""
import sys,pathlib; HERE=pathlib.Path(__file__).resolve().parent; sys.path[:0]=[str(HERE),str(HERE.parent)]
import sys,os,pickle; 
import numpy as np, math
from scipy.stats import norm,beta
import certified_level as cl
lev=np.exp(-cl.LOG_STEP*np.arange(int(cl.LOG_FLOOR/cl.LOG_STEP)+1)); zl=norm.isf(lev)
def table(n,cells):
    f=str(HERE/f"tab_{n}_{cells}.pkl")
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    t=cl.class_table(n=n,cuts=cl.partition(cells=cells,reach=math.log(4.0*n))); pickle.dump(t,open(f,'wb')); return t
def region(c0,c1,q):
    """y threshold (normal score) as fn of x score: miss if y > ymax(x). (x/c0)^q+(y/c1)^q<=1 on positive parts."""
    def ymax(x):
        x=np.maximum(x,0); r=1-(x/c0)**q if np.isfinite(q) else (x<=c0)*1.0
        return np.where(r>=0 if np.isfinite(q) else x<=c0,c1*np.maximum(r,0)**(1/q) if np.isfinite(q) else c1,-np.inf)
    return ymax
def outP(FX,FY,ymax,upper):
    """bounds on P((X,Y) outside D). FX[k]=P(pX<lev_k). bins X in [lev_{k+1},lev_k)."""
    K=FX.shape[1]-1; mass=np.maximum(FX[:,:-1]-FX[:,1:],0)      # pX in [lev_{k+1},lev_k): score in (zl_k, zl_{k+1}]
    yb=ymax(zl[1:] if upper else np.where(np.isfinite(zl[:-1]),zl[:-1],-9.))   # smallest allowed y (upper) / largest (lower)
    # miss iff score_y > yb  <=> pY < sf(yb)
    p=norm.sf(yb); idx=-np.log(np.clip(p,lev[-1],1))/cl.LOG_STEP
    k=np.floor(idx+1e-9).astype(int) if upper else np.ceil(idx-1e-9).astype(int); k=np.clip(k,0,K)
    G=np.where(np.isneginf(yb),1.0,FY[:,k])
    tot=mass@G.T+FX[:,[K]]
    y0=float(ymax(np.array([-9.]))[0]); i0=-math.log(max(norm.sf(y0),lev[-1]))/cl.LOG_STEP; k0=min(K,int(math.floor(i0) if upper else math.ceil(i0)))
    tot+= (1-FX[:,[0]])@FY[:,[k0]].T
    return np.minimum(tot,1)
def cert(neg,pos,ymax,path=False):
    def both(a,b,up): 
        N,P=getattr(neg,a),getattr(pos,b); return outP(N,P[::-1],ymax,up)+outP(N[::-1],P,ymax,up)
    box=both("single","single",True); inn=both("single","single",False); R=both("merged","single",True)-inn[:-1]; A=both("single","merged",True)-inn[:,:-1]
    M,L=box.shape; V=np.full((M,L),-np.inf); V[0,0]=box[0,0]
    for i in range(M):
        for j in range(L):
            if i: V[i,j]=max(V[i,j],V[i-1,j]+R[i-1,j])
            if j: V[i,j]=max(V[i,j],V[i,j-1]+A[i,j-1])
    return V[-1,-1]
def solve(neg,pos,q,asp,al):
    lo,hi=1.,7.
    while hi-lo>.004:
        c=(lo+hi)/2
        if cert(neg,pos,region(c*asp,c/asp,q))<=al: hi=c
        else: lo=c
    return hi
if __name__=="__main__":
    n0,n1,cells=map(int,sys.argv[1:4]); N=table(n0,cells); P=table(n1,cells) if n1!=n0 else N
    for q in (1.5,2,2.5,3,4,8,np.inf):
        print(f"{n0}/{n1} cells {cells} q={q}: c at .05/.2/.5 = "+"/".join(f"{solve(N,P,q,1.0,a):.3f}" for a in (.05,.2,.5)),flush=True)
