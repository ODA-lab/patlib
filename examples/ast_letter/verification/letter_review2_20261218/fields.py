"""段階1（倍精度）: 3音場・誤差つき240音場・61音場の U_ac(a=1) を 0.5 mm 格子で作る。使い方: JAX_ENABLE_X64=1 python fields.py <code> <results> <pen_dir>"""
import sys,os,json,time,types
CODE,RES,PEN=sys.argv[1:4];sys.argv=sys.argv[:1];sys.path.insert(0,CODE);OUT=os.path.dirname(os.path.abspath(__file__))
import numpy as np,jax;jax.config.update('jax_enable_x64',True)
src=open(CODE+'/hshape.py').read().replace('float32','float64').replace('complex64','complex128')
S=types.ModuleType('hs64');exec(compile(src,'hs64','exec'),S.__dict__)
from hsim import medium,particle,horizontal_array
import htraj
t0=time.time();arr=horizontal_array();T0=S.TGT;n=41;ax=np.linspace(-.01,.01,n)
g=np.stack(np.meshgrid(ax+T0[0],ax+T0[1],ax+T0[2],indexing='ij'),-1).reshape(-1,3);T,dT=S.transfer(arr,g);print('transfer',time.time()-t0,flush=True)
R=particle.radius;r0=medium.density;c0=medium.sound_speed;om=2*np.pi*4e4
def uac(e):
    p=T@e;gg=np.einsum('mnk,n->mk',dT,e)
    return 2*np.pi*R**3*r0*(particle.f1(medium)*np.abs(p)**2/(3*r0**2*c0**2)-particle.f2(medium)*np.sum(np.abs(gg)**2,-1)/(r0*om)**2/2),float(np.abs(p).max())
base=np.load(RES+'/hopt_cap_phases.npz')['focus']
P={'focus':base,'kappa':np.load(PEN+'/part4_phases.npz')['lam_pert2'],'dU':np.load(RES+'/hopt_cap_ms_phases.npz')['dU_pert0']}
E={k:np.exp(1j*v) for k,v in P.items()};rng=np.random.default_rng(20261218);q=2*np.pi/32
for k,ph in P.items():
    for i in range(20):
        E[f'{k}|ph0.1|{i}']=np.exp(1j*(ph+rng.standard_normal(512)*.1));E[f'{k}|ph0.2|{i}']=np.exp(1j*(ph+rng.standard_normal(512)*.2))
        E[f'{k}|amp10|{i}']=(1+.1*rng.standard_normal(512))*np.exp(1j*ph);E[f'{k}|quant32|{i}']=np.exp(1j*np.round((ph+rng.uniform(0,q))/q)*q)   # 量子化は刻みの原点を乱数でずらして20通り
rows=json.load(open(RES+'/htraj.json'))['rows'];phs=htraj.regen_phases(arr)
print('focus phase diff',np.abs(np.angle(np.exp(1j*(phs[0]-base)))).max())
for r in rows:E[f"f61|{r['s']}"]=np.exp(1j*phs[r['s']])
U={};pm={}
for i,(k,e) in enumerate(E.items()):
    u,p=uac(e);U[k]=u.reshape(n,n,n);pm[k]=p
np.savez(OUT+'/fields.npz',**U);json.dump(dict(pmax_a1=pm,f1=particle.f1(medium),f2=particle.f2(medium),mass=particle.mass,rho0=r0,c0=c0,radius=R),open(OUT+'/fields.json','w'),indent=1);print('done',len(U),time.time()-t0)
