import sys,pathlib; HERE=pathlib.Path(__file__).resolve().parent; sys.path[:0]=[str(HERE),str(HERE.parent)]
import sys; 
import numpy as np
from scipy.stats import norm,beta
from region_exact import region
class RBand:
    def __init__(s,n0,n1,ymax,xmax,K=40,grid=None):
        s.n0,s.n1=n0,n1; g=np.arange(n0+1)/n0 if grid is None else grid; s.g=g
        xs=np.linspace(0,xmax,K+1); s.iU=[];s.iL=[];s.bu=[];s.bl=[]
        i0=np.arange(1,n0+1); i1=np.arange(1,n1+1)
        for a,b in [(0.0,ymax(np.array([-1.]))[0])]+[(xs[k+1],float(ymax(xs[k:k+1])[0])) for k in range(K)]:
            pa,pb=norm.sf(a),norm.sf(b); l0=beta.ppf(pa,i0,n0+1-i0); h0=1-l0[::-1]; l1=beta.ppf(pb,i1,n1+1-i1); h1=1-l1[::-1]
            s.iU.append(np.searchsorted(l0,g,side='right')+1)   # min i with l_i>t (n0+1 if none)
            s.iL.append(np.searchsorted(h0,g,side='left'))      # #{h_i<t}
            s.bu.append(np.concatenate([h1,[1.0]])); s.bl.append(np.concatenate([[0.0],l1]))
        s.iU=np.array(s.iU);s.iL=np.array(s.iL);s.bu=np.array(s.bu);s.bl=np.array(s.bl);s.k=np.arange(len(s.iU))[:,None]
    def __call__(s,p):
        U=s.bu[s.k,p[s.iU]].max(0); L=s.bl[s.k,p[s.iL]].min(0)
        L=L.copy();U=U.copy(); L[s.g>=1]=1;U[s.g>=1]=1; L[0]=0 if s.g[0]==0 else L[0]; return L,U
