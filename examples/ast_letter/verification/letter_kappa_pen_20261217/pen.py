"""κ_min 最適化：極小点の位置に罰則を加え、最良点へ戻す処理と学習率の半減をなくした版（300回）。
目的 = -κ_min + 音圧制約の罰則(hopt_cap と同じ) + w*max(0, |r*-目標| - D0)^2   [mm]
r* は格子上の極小点から1回のニュートン補正で求めた極小位置（位相で微分できる）。D0=2.7 mm（採用条件は従来どおり格子点で3 mm以内）。
使い方: python pen.py <code> pilot|run <w,...> <開始位相,...> <出力名>"""
import sys,os,json,time
CODE,mode,ws,starts,name=sys.argv[1:6];sys.argv=sys.argv[:1];sys.path.insert(0,CODE);OUT=os.path.dirname(os.path.abspath(__file__))
import numpy as np,jax,jax.numpy as jnp
import hopt_cap as C,hopt512 as M,hshape as HS
from hgs_sweep_lib import gs_rand
K=3.0;D0=2.7;T0=M.TGT;H=M.H
def f(ph,Ts,dTs,Tp,Tq,off,w):
    a=C.amp(ph,Tp,K);U,_=M.uac_pts(ph,Ts,dTs);U=a*a*U/M.MG   # 単位 m（重力項は別に加える）
    Hd=[(U[1+2*i]+U[2+2*i]-2*U[0])/H**2 for i in range(3)];k=7;Hm=[[0]*3 for _ in range(3)]
    for i in range(3):Hm[i][i]=Hd[i]
    for i in range(3):
        for j in range(i+1,3):
            Hm[i][j]=Hm[j][i]=(U[k]+U[k+3]-U[k+1]-U[k+2])/(4*H**2);k+=4
    Hm=jnp.array(Hm);g=jnp.array([(U[1+2*i]-U[2+2*i])/(2*H) for i in range(3)])+jnp.array([0.,0.,1.])
    d=-jnp.linalg.solve(Hm+1e-3*jnp.eye(3)*jnp.trace(Hm),g)*1e3        # mm
    d=H*1e3*jnp.tanh(d/(H*1e3))                                          # 補正は1格子以内
    dist=jnp.sqrt(jnp.sum((off+d)**2)+1e-12)
    return -jnp.linalg.eigvalsh(Hm)[0]*1e-3+C.gpen(ph,Tq,a)+w*jnp.maximum(0.,dist-D0)**2
G_=jax.jit(jax.grad(f))
def run(ph0,w,iters=300,lr=.03):
    ph=ph0.copy();m=np.zeros_like(ph);v=np.zeros_like(ph);best=None;hist=[]
    for it in range(1,iters+1):
        Uac,pabs,a,i3,pout=C.state(ph,K);info=i3 or M.analyze(Uac,M.Zg,a,M.n,near_mm=18.)
        if info is None: hist.append(dict(it=it,none=True));break
        d=float(np.linalg.norm(info['pos_mm']));out=a*pout/C.PREF
        hist.append(dict(it=it,a=a,out=out,lam=info['lam_min'],dU=info['dU_mm'],pos=info['pos_mm'],dist=d,in3=i3 is not None))
        if i3 and out<=1.001 and (best is None or i3['lam_min']>best[0]):best=(i3['lam_min'],ph.copy(),it)
        c=np.array(info['idx']);c=np.clip(c,1,M.n-2);Tp=jnp.asarray(M.T[np.argsort(pabs.ravel())[-50:]])
        Tq=jnp.asarray(C.Tg[np.argsort(np.abs(C.Tg@np.exp(1j*ph).astype(np.complex64)))[-50:]])
        ids=[M.lin(c+o) for o in M.STENCIL]
        g=np.asarray(G_(jnp.asarray(ph,jnp.float32),jnp.asarray(M.T[ids]),jnp.asarray(M.dT[ids]),Tp,Tq,jnp.asarray(info['pos_mm'],jnp.float32),w))
        if not np.isfinite(g).all(): hist[-1]['nan']=True;g=np.nan_to_num(g,nan=0,posinf=0,neginf=0)
        m=.9*m+.1*g;v=.999*v+.001*g*g;ph=ph-lr*(m/(1-.9**it))/(np.sqrt(v/(1-.999**it))+1e-8)
    return best,hist
def fine_kappa(ph,r):
    h=2.5e-4;ax=np.arange(-8,9)*h;c=T0+np.array(r['pos_mm'])*1e-3
    X,Y,Z=np.meshgrid(*[ax+q for q in c],indexing='ij');t,dt=HS.transfer(M.arr,np.stack([X,Y,Z],-1).reshape(-1,3))
    U=r['a']**2*HS.u_ac(t,dt,ph)[0].reshape(17,17,17)+M.MG*Z;q=U[5:12,5:12,5:12];j=tuple(np.array(np.unravel_index(q.argmin(),q.shape))+5)
    return float(np.linalg.eigvalsh(HS.hessian(U,j,h))[0]/M.MG*1e-3)
rng=np.random.default_rng(11)
sq=lambda d,pl:[T0+np.array(o) for o in([(0,s1*d,s2*d) for s1 in(1,-1) for s2 in(1,-1)] if pl=='yz' else [(s1*d,s2*d,0) for s1 in(1,-1) for s2 in(1,-1)])]
ring=lambda ds:[T0+np.array((0,4e-3*np.cos(t),4e-3*np.sin(t))) for t in np.deg2rad(ds)]
I={'focus':M.base,'ring6_4':gs_rand(ring(np.arange(0,360,60))),'sq_yz3':gs_rand(sq(3e-3,'yz')),'sq_xy4':gs_rand(sq(4e-3,'xy')),'tri_down4':gs_rand(ring([270,30,150]))}
for i in range(3):I[f'pert{i}']=M.base+rng.standard_normal(512)*.5
res={};phs={}
for w in map(float,ws.split(',')):
    for s in (I if starts=='all' else starts.split(',')):
        t=time.time();b,h=run(I[s],w);key=f'lam_{s}' if mode=='run' else f'w{w:g}_{s}';D=[x['dist'] for x in h if 'dist' in x]
        r=C.evaluate(b[1],K);r.update(w=w,n_iter=len(h),best_iter=b[2],max_dist=max(D),final_dist=float(np.linalg.norm(r['pos_mm'])),frac_in3=float(np.mean([x.get('in3',False) for x in h])),nan=sum('nan' in x for x in h),hist=h)
        if mode=='run': r['kappa_025']=fine_kappa(b[1],r);r['out_fine_top400']=C.refine_max(b[1],C.G,C.Tg,top=400)[0]*r['a']/C.PREF
        res[key]=r;phs[key]=b[1]
        hide=('hold_rate',) if mode=='pilot' else ()
        print(key,{q:(round(r[q],3) if isinstance(r[q],float) else r[q]) for q in('lam_min','kappa_025','dU_mm','hold_rate','a','pos_mm','best_iter','max_dist','frac_in3','n_iter','nan','out_ratio_fine','out_fine_top400','capped') if q in r and q not in hide},round(time.time()-t),'s',flush=True)
        json.dump(res,open(f'{OUT}/{name}.json','w'));np.savez(f'{OUT}/{name}_phases.npz',**phs)
