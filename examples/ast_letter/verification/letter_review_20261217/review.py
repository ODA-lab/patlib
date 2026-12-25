"""査読対応の確認計算（倍精度）。使い方: JAX_ENABLE_X64=1 python review.py <code> <results> <pen_dir>"""
import sys,os,json,time,types
CODE,RES,PEN=sys.argv[1:4];sys.argv=sys.argv[:1];sys.path.insert(0,CODE);OUT=os.path.dirname(os.path.abspath(__file__))
import numpy as np,jax;jax.config.update('jax_enable_x64',True)
from scipy import ndimage,stats
src=open(CODE+'/hshape.py').read().replace('float32','float64').replace('complex64','complex128')
S=types.ModuleType('hs64');exec(compile(src,'hs64','exec'),S.__dict__)
from hsim import medium,particle,horizontal_array
MG=S.MG;m=particle.mass;MU=1.81e-5;R=particle.radius;CD=6*np.pi*MU*R;rho=medium.density;T0=S.TGT;t0=time.time()
arr=horizontal_array();log=lambda *a:print(*a,f'{time.time()-t0:.0f}s',flush=True)
cj=json.load(open(RES+'/hopt_cap.json'));ms=json.load(open(RES+'/hopt_cap_ms.json'));p4=json.load(open(PEN+'/part4.json'))
base=np.load(RES+'/hopt_cap_phases.npz')['focus']
F={'focus':(base,cj['focus']),'kappa':(np.load(PEN+'/part4_phases.npz')['lam_pert2'],p4['lam_pert2']),'dU':(np.load(RES+'/hopt_cap_ms_phases.npz')['dU_pert0'],ms['dU_pert0'])}
rng=np.random.default_rng(7);dr0=rng.standard_normal((1000,3))*1e-3;v0=rng.standard_normal((1000,3))*.1
def field(h,phs):
    n=int(round(.02/h))+1;ax=np.linspace(-.01,.01,n);g=np.stack(np.meshgrid(ax+T0[0],ax+T0[1],ax+T0[2],indexing='ij'),-1).reshape(-1,3)
    U=np.empty((len(phs),len(g)))
    for i in range(0,len(g),16384):
        t,dt=S.transfer(arr,g[i:i+16384])
        for k,p in enumerate(phs):
            e=np.exp(1j*p);pp=t@e;gg=np.einsum('mnk,n->mk',dt,e);om=2*np.pi*4e4;r0=medium.density;c0=medium.sound_speed
            U[k,i:i+16384]=2*np.pi*R**3*r0*(particle.f1(medium)*np.abs(pp)**2/(3*r0**2*c0**2)-particle.f2(medium)*np.sum(np.abs(gg)**2,-1)/(r0*om)**2/2)
    return U.reshape(len(phs),n,n,n),g[:,2].reshape(n,n,n)
def metrics(U,h,ref=None):
    """ref: 基準の極小位置[mm]。なければ目標から3 mm以内で最も低い極小。あれば ref から1 mm以内の最も低い極小（同じ井戸を追う）"""
    n=U.shape[0];mn=ndimage.minimum_filter(U,size=3,mode='nearest');C=np.argwhere(U==mn);C=C[((C>0)&(C<n-1)).all(1)]
    P=(C-n//2)*h*1e3;pick=lambda q:tuple(int(v) for v in min(C[q],key=lambda t:U[tuple(t)]))
    low=pick(np.linalg.norm(P,axis=1)<=3+1e-9);c=low if ref is None else pick(np.linalg.norm(P-ref,axis=1)<=1+1e-9)
    ev=np.linalg.eigvalsh(S.hessian(U,c,h))/MG*1e-3;lev,sad,cap=S.flood(U,c)
    return dict(c=c,pos=[(v-n//2)*h*1e3 for v in c],same_as_lowest=c==low,kappa=float(ev[0]),dU=float((lev-U[c])/MG*1e3),saddle=[(v-n//2)*h*1e3 for v in sad],capped=bool(cap),lev=float(lev))
def tri(A,x):
    n=A.shape[0];i=np.clip(np.floor(x).astype(int),0,n-2);t=x-i;o=0
    for a in(0,1):
        for b in(0,1):
            for c in(0,1):
                w=(t[:,0] if a else 1-t[:,0])*(t[:,1] if b else 1-t[:,1])*(t[:,2] if c else 1-t[:,2])
                q=A[i[:,0]+a,i[:,1]+b,i[:,2]+c];o=o+(w[:,None]*q if q.ndim>1 else w*q)
    return o
def force(U,h):return -np.stack(np.gradient(U,h),-1)
def sim(U,h,c,dr,v,dt,SN=False,tmax=1.):
    """htraj.simulate と同じ手順。脱出は境界から1 mm（格子によらず一定）。戻り値: 保持, 最終位置"""
    n=U.shape[0];Fg=force(U,h);r=np.array(c,float)*h+dr;v=v.copy();al=np.ones(len(r),bool);L=(n-1)*h
    lo,hi=1e-3,L-1e-3;remax=0.
    def drag(v):
        if not SN:return CD/m*v
        Re=rho*2*R*np.linalg.norm(v,axis=1,keepdims=True)/MU;return CD/m*v*(1+.15*Re**.687)
    a=tri(Fg,r/h)/m-drag(v);fin=r.copy()
    for s in range(int(round(tmax/dt))):
        vh=v+.5*dt*a;r=r+dt*vh;al&=~((r<lo-1e-12)|(r>hi+1e-12)).any(1)
        if not al.any():break
        a=tri(Fg,np.clip(r,0,L)/h)/m-drag(vh);v=vh+.5*dt*a
    return al,r
def descend(U,h,r):
    """最後の位置から勾配をたどる（格子力の三線形補間、歩幅は最大曲率で決める）。落ちた先に最も近い格子極小の番号（領域端なら-1）"""
    n=U.shape[0];Fg=force(U,h);r=r.copy();L=(n-1)*h;out=np.zeros(len(r),bool)
    kmax=max(np.abs(np.gradient(Fg[...,i],h,axis=i)).max() for i in range(3));eta=.4/kmax
    for _ in range(40000):
        f=tri(Fg,r/h);f[out]=0;r=r+eta*f;out|=((r<=0)|(r>=L)).any(1);r=np.clip(r,0,L)
        if np.abs(eta*f).max()<1e-11:break
    mn=ndimage.minimum_filter(U,size=3,mode='nearest');C=np.argwhere(U==mn);C=C[((C>0)&(C<n-1)).all(1)]
    D=np.linalg.norm(r[:,None]/h-C[None],axis=2);j=D.argmin(1);return np.where(out,-1,j),C,D.min(1)*h*1e3
def steep(U,x):
    """照合用: 格子上の26近傍最急降下"""
    n=U.shape[0];o=np.array([d for d in np.ndindex(3,3,3) if d!=(1,1,1)])-1;res=[]
    for c in np.clip(np.rint(x).astype(int),0,n-1):
        while True:
            q=c+o;q=q[((q>=0)&(q<n)).all(1)];s=(U[tuple(c)]-U[tuple(q.T)])/np.linalg.norm(q-c,axis=1);k=s.argmax()
            if s[k]<=0:break
            c=q[k]
        res.append(tuple(c))
    return res
if __name__=='__main__':
    res={};names=list(F);Um={};Mm={}
    for h in(5e-4,2.5e-4):
        Ua,Z=field(h,[F[k][0] for k in names]);log('field',h)
        for i,k in enumerate(names):
            U=F[k][1]['a']**2*Ua[i]+MG*Z;Um[k,h]=U;Mm[k,h]=metrics(U,h,np.array(F[k][1]['pos_mm']))
            log(k,h,{a:b for a,b in Mm[k,h].items() if a!='lev'})
    for k in names:
        rec=res[k]=dict(a=F[k][1]['a'],grid05=Mm[k,5e-4],grid025=Mm[k,2.5e-4]);H={}
        orig=np.array(F[k][1]['hold']);rec['orig']=dict(hold=float(orig.mean()),dU=F[k][1]['dU_mm'],kappa=F[k][1]['lam_min'])
        for t,h,dt in(('a',5e-4,2e-4),('b',5e-4,1e-4),('c',2.5e-4,2e-4),('d',2.5e-4,1e-4)):
            al,fin=sim(Um[k,h],h,Mm[k,h]['c'],dr0,v0,dt);H[t]=al
            if t=='a':fa=fin
            rec['conv_'+t]=float(al.mean());rec['changed_vs_a_'+t]=[int((H['a']&~al).sum()),int((~H['a']&al).sum())]
        rec['a_vs_original_mismatch']=int((H['a']!=orig).sum());log(k,'conv',{q:v for q,v in rec.items() if q.startswith(('conv','chang','a_vs'))})
        U=Um[k,5e-4];M0=Mm[k,5e-4];c=M0['c']
        rec['SN']=float(sim(U,5e-4,c,dr0,v0,2e-4,SN=True)[0].mean());rec['SN_dt01']=float(sim(U,5e-4,c,dr0,v0,1e-4,SN=True)[0].mean());rec['SN_grid025']=float(sim(Um[k,2.5e-4],2.5e-4,Mm[k,2.5e-4]['c'],dr0,v0,2e-4,SN=True)[0].mean())
        rec['same_start_grid025']=float(sim(Um[k,2.5e-4],2.5e-4,tuple(2*q for q in c),dr0,v0,2e-4)[0].mean())
        for s in(.5,1.5):rec[f'pert{s}']=float(sim(U,5e-4,c,dr0*s,v0*s,2e-4)[0].mean())
        c9=tuple(q-2 for q in c);lev,sad,cap=S.flood(U[2:-2,2:-2,2:-2],c9);rec['dU_9mm']=float((lev-U[c])/MG*1e3);rec['cap_9mm']=bool(cap)
        # エネルギー
        x0=(np.array(c)*5e-4+dr0)/5e-4;U0=tri(U,x0);E0=.5*m*(v0**2).sum(1)+U0-U[c];chi=E0/(M0['dU']*1e-3*MG);lt=chi<1;al=H['a']
        lab=ndimage.label(U<M0['lev'])[0];w=lab==lab[c];ins=w[tuple(np.rint(x0).astype(int).T)]
        rec['chi']=dict(frac_lt1=float(lt.mean()),n_lt1=int(lt.sum()),ret_lt1=float(al[lt].mean()),n_ret_lt1=int(al[lt].sum()),ret_ge1=float(al[~lt].mean()),n_ret_ge1=int(al[~lt].sum()),lost_lt1=int((lt&~al).sum()),lost_lt1_start_outside_well=int((lt&~al&~ins).sum()),start_outside_lt1=int((lt&~ins).sum()),chi_min=float(chi.min()),chi_med=float(np.median(chi)),
            chi_of_lost_inside=np.sort(chi[lt&~al&ins]).round(3).tolist())
        # 別の井戸
        j,C,D=descend(U,5e-4,fa[al]);home=int(np.argmin(np.linalg.norm(C-np.array(c),axis=1)));st=steep(U,fa[al]/5e-4);js=np.array([q!=tuple(c) for q in st])
        dif=j!=home;j0,_,_=descend(U,5e-4,np.array(c)*5e-4+dr0[al]);ja,_,_=descend(U,5e-4,np.array(c)*5e-4+dr0);rec['start_in_other_well_all1000']=int((ja!=home).sum());rec['start_in_other_well_retained']=int(((ja!=home)&al).sum());u,ct=np.unique(j[dif],return_counts=True)
        rec['other_well']=dict(n_ret=int(al.sum()),n_other=int(dif.sum()),frac=float(dif.mean()),n_edge=int((j==-1).sum()),n_other_grid_steepest=int(js.sum()),agree=int((js==dif).sum()),started_other=int((j0!=home).sum()),other_and_started_other=int((dif&(j0!=home)).sum()),max_gap_mm=float(D[j>=0].max()),
            dest=[dict(pos=[(q-20)*.5 for q in C[a].tolist()] if a>=0 else 'edge',n=int(b)) for a,b in sorted(zip(u,ct),key=lambda z:-z[1])])
        log(k,json.dumps({q:rec[q] for q in('SN','SN_dt01','SN_grid025','same_start_grid025','start_in_other_well_all1000','start_in_other_well_retained','pert0.5','pert1.5','dU_9mm','cap_9mm','chi','other_well')}))
        json.dump(res,open(OUT+'/review.json','w'),indent=1);np.savez(OUT+f'/trials_{k}.npz',chi=chi,**{'hold_'+q:v for q,v in H.items()},final=fa,other=dif)
    # 勾配確認で外れた1方向（pert の1本目）
    r5=np.random.default_rng(5);ph=base+r5.standard_normal(512)*.3;ds=[r5.standard_normal(512) for _ in range(18)];A=.3;g={}
    eps=[3e-3,1.5e-3,1e-3,3e-4];h=5e-4;d=ds[12]/np.linalg.norm(ds[12]);n=41;ts=np.unique(np.r_[0,np.array(eps),-np.array(eps)])
    ax=np.linspace(-.01,.01,n);Ua,Z=field(h,[ph+t*d for t in ts]);ML=[metrics(A*A*u+MG*Z,h) for u in Ua];z=list(ts).index(0);c,s=ML[z]['c'],tuple(int(round(v/.5))+20 for v in ML[z]['saddle'])
    fx=[(A*A*(u[s]-u[c])+MG*(Z[s]-Z[c]))/MG*1e3 for u in Ua]
    for e in eps:
        i,q=[int(np.argmin(abs(ts-v))) for v in(e,-e)];g[str(e)]=dict(fd_full=(ML[i]['dU']-ML[q]['dU'])/(2*e),fd_fixed_points=(fx[i]-fx[q])/(2*e),same_min=ML[i]['c']==ML[q]['c']==c,same_saddle=ML[i]['saddle']==ML[q]['saddle']==ML[z]['saddle'])
    res['gradcheck']=dict(dU=ML[z]['dU'],min=ML[z]['pos'],saddle=ML[z]['saddle'],fd=g);log('grad',json.dumps(res['gradcheck']))
    gj=json.load(open(RES+'/hgradcheck.json'));ag={}
    for nm,p0,off in(('dU_k1.5',np.load(RES+'/hopt_cap_phases.npz')['dU_k1.5_focus'],6),('pert',ph,12)):
        D=[x/np.linalg.norm(x) for x in ds[off:off+6]];Ua,Z=field(h,[p0+q*3e-3*x for x in D for q in(1,-1)]);V=[metrics(A*A*u+MG*Z,h)['dU'] for u in Ua]
        ag[nm]=[dict(ad=x['ad_dU'],fd32=x['fd_dU'],fd64=(V[2*i]-V[2*i+1])/6e-3,err_pct=100*abs(x['ad_dU']/((V[2*i]-V[2*i+1])/6e-3)-1)) for i,x in enumerate(gj[nm])]
    res['gradcheck12']=ag;log(json.dumps(ag))
    # 再現用の値
    import hpglobal as HG
    G=HG.global_points()-T0;res['repro']=dict(absorption_db_m=medium.absorption_db_per_m(4e4),c0=medium.sound_speed,rho0=medium.density,workspace_mm=[(G.min(0)*1e3).round(2).tolist(),(G.max(0)*1e3).round(2).tolist()],n_workspace=len(G),pos_mm=[((arr.positions()-T0).min(0)*1e3).round(2).tolist(),((arr.positions()-T0).max(0)*1e3).round(2).tolist()]);log(res['repro'])
    json.dump(res,open(OUT+'/review.json','w'),indent=1)
