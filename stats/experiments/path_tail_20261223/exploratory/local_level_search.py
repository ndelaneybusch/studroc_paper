import sys,pathlib; HERE=pathlib.Path(__file__).resolve().parent; sys.path[:0]=[str(HERE),str(HERE.parent)]
import sys; seed,steps,sec=int(sys.argv[6]),int(sys.argv[7]),float(sys.argv[8]); sys.argv=sys.argv[:6]
from local_level import *; from worst_staircase import RankPool; from scipy.special import expit; import time
def Hstat(pool,J,Ht):
    reps=len(pool.negatives); C=np.stack([np.zeros(reps,int)]+[(pool.positives<=h).sum(1) for h in Ht],1); sg=np.searchsorted(J,pool.negatives.ravel(),side='right'); P=np.zeros((reps,n0+2),int);P[:,-1]=n1
    P[:,1:-1]=C[np.repeat(np.arange(reps),n0),sg].reshape(reps,n0); e=np.r_[0,Ht]; jj=np.r_[0,J,1]; out=np.full(reps,9.); c=np.arange(n1+1)
    pts=[]
    for k in range(len(J)): pts+=[(J[k],e[k+1],'U'),(J[k],e[k],'L')]
    pts.append((1.0,e[-1],'L'))
    for k in range(1,len(e)): m=expit((np.log(jj[k]/(1-jj[k]))+np.log(min(jj[k+1],1-1e-4)/(1-min(jj[k+1],1-1e-4))))/2); pts.append((m,e[k],'B'))
    for t,r,w in pts:
        f=binom.pmf(np.arange(n0+1),n0,t); (bu,pu),(bl,pl)=B(t,r)
        for d,b,p in (('U',bu,pu),('L',bl,pl)):
            if w in (d,'B'):
                A=(binom.cdf(c,n1,r)[P[:,1:]] if d=='U' else binom.sf(c-1,n1,r)[P[:,:-1]])@f; i=np.searchsorted(b,A+1e-12,side='right'); out=np.minimum(out,np.where(i>0,p[np.maximum(i-1,0)],0))
    return out
rng=np.random.default_rng(seed); pool=RankPool(n0=n0,n1=n1,reps=3000,seed=7); x=np.concatenate([np.linspace(-np.log(n),np.log(n),steps) for n in (n0,n1)])+rng.normal(0,.25,2*steps)
cr=lambda x,p:np.quantile(Hstat(p,expit(np.sort(x[:steps])),expit(np.sort(x[steps:]))),al)
f=cr(x,pool);s=.4;T=time.time();ev=0
while time.time()-T<sec:
    y=x+s*(rng.random(2*steps)<max(.15,1.5/steps))*rng.standard_normal(2*steps); g=cr(y,pool); ev+=1
    if g<f:x,f,s=y,g,min(1,s*1.3)
    else:s=max(.05,s*.98)
F=np.concatenate([Hstat(RankPool(n0=n0,n1=n1,reps=6000,seed=900+b),expit(np.sort(x[:steps])),expit(np.sort(x[steps:]))) for b in range(4)])
print(f"H search {n0}/{n1} a={al} steps={steps} seed={seed} evals={ev}: searched z {norm.isf(f):.3f} fresh z {norm.isf(np.quantile(F,al)):.3f} J={np.round(expit(np.sort(x[:steps])),3)} H={np.round(expit(np.sort(x[steps:])),3)}",flush=True)
