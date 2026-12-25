"""numpy だけの部品: 極小点・κ_min・ΔU（hshape.py と同じ手順）、軌道（htraj.simulate と同じ手順）、勾配をたどる処理"""
import heapq,numpy as np
from scipy import ndimage
H=5e-4;G=9.80665;MU=1.81e-5
def hessian(U,idx,h):
    Hm=np.zeros((3,3));e=np.eye(3,dtype=int);c=U[tuple(idx)];x=np.array(idx)
    for a in range(3):
        Hm[a,a]=(U[tuple(x+e[a])]+U[tuple(x-e[a])]-2*c)/h**2
        for b in range(a+1,3):Hm[a,b]=Hm[b,a]=(U[tuple(x+e[a]+e[b])]+U[tuple(x-e[a]-e[b])]-U[tuple(x+e[a]-e[b])]-U[tuple(x-e[a]+e[b])])/(4*h**2)
    return Hm
def flood(U,start):
    n0,n1,n2=U.shape;best=np.full(U.shape,np.inf);best[start]=U[start];pq=[(U[start],start,start)];seen=np.zeros(U.shape,bool)
    while pq:
        lev,c,am=heapq.heappop(pq)
        if seen[c]:continue
        seen[c]=True;i,j,k=c
        if i in(0,n0-1) or j in(0,n1-1) or k in(0,n2-1):return lev,am,am==c
        for d in((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
            q=(i+d[0],j+d[1],k+d[2])
            if seen[q]:continue
            nl=max(lev,U[q]);na=q if U[q]>=lev else am
            if nl<best[q]:best[q]=nl;heapq.heappush(pq,(nl,q,na))
def minima(U):
    n=U.shape[0];C=np.argwhere(U==ndimage.minimum_filter(U,size=3,mode='nearest'));return C[((C>0)&(C<n-1)).all(1)]
def metrics(U,MG,near=3.,xpos=False,idx=None):
    """目標から near mm 以内で最も低い極小（xpos: x>0 側に限る。idx: 指定の格子点を使う）"""
    n=U.shape[0]
    if idx is None:
        C=minima(U);P=(C-n//2)*H*1e3;q=np.linalg.norm(P,axis=1)<=near+1e-9
        if xpos:q&=P[:,0]>0
        if not q.any():return None
        idx=min(C[q],key=lambda t:U[tuple(t)])
    c=tuple(int(v) for v in idx);w,V=np.linalg.eigh(hessian(U,c,H));lev,sad,cap=flood(U,c)
    return dict(c=c,pos=[(v-n//2)*H*1e3 for v in c],kappa=float(w[0]/MG*1e-3),evec=V[:,0].tolist(),kappas=(w/MG*1e-3).tolist(),dU=float((lev-U[c])/MG*1e3),saddle=[(v-n//2)*H*1e3 for v in sad],capped=bool(cap))
def tri(A,x):
    n=A.shape[0];i=np.clip(np.floor(x).astype(int),0,n-2);t=x-i;o=0
    for a in(0,1):
        for b in(0,1):
            for c in(0,1):
                w=(t[:,0] if a else 1-t[:,0])*(t[:,1] if b else 1-t[:,1])*(t[:,2] if c else 1-t[:,2]);q=A[i[:,0]+a,i[:,1]+b,i[:,2]+c];o=o+(w[:,None]*q if q.ndim>1 else w*q)
    return o
def sim(U,c,dr,v,m,R,dt=2e-4,tmax=1.):
    """戻り値: 保持したか、1秒後の位置[m]（格子原点基準）、極小点からの最大距離[m]"""
    n=U.shape[0];Fg=-np.stack(np.gradient(U,H),-1);r0=np.array(c,float)*H;r=r0+dr;v=v.copy();al=np.ones(len(r),bool);L=(n-1)*H;CD=6*np.pi*MU*R
    a=tri(Fg,r/H)/m-CD/m*v;dmax=np.linalg.norm(r-r0,axis=1)
    for s in range(int(round(tmax/dt))):
        vh=v+.5*dt*a;r=r+dt*vh;al&=~((r<1e-3-1e-12)|(r>L-1e-3+1e-12)).any(1)
        if not al.any():break
        dmax=np.maximum(dmax,np.linalg.norm(r-r0,axis=1));a=tri(Fg,np.clip(r,0,L)/H)/m-CD/m*vh;v=vh+.5*dt*a
    return al,r,dmax
def descend(U,r):
    """位置 r から勾配をたどり、落ちた先に最も近い格子極小の格子番号を返す（領域の端に出たら None）"""
    n=U.shape[0];Fg=-np.stack(np.gradient(U,H),-1);r=r.copy();L=(n-1)*H;out=np.zeros(len(r),bool)
    eta=.4/max(np.abs(np.gradient(Fg[...,i],H,axis=i)).max() for i in range(3))
    for _ in range(40000):
        f=tri(Fg,r/H);f[out]=0;r=r+eta*f;out|=((r<=0)|(r>=L)).any(1);r=np.clip(r,0,L)
        if np.abs(eta*f).max()<1e-11:break
    C=minima(U);j=np.linalg.norm(r[:,None]/H-C[None],axis=2).argmin(1);return [None if o else tuple(int(v) for v in C[k]) for o,k in zip(out,j)]
