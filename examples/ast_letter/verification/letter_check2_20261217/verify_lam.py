"""再実行解の確認: 0.25 mm 格子での κ_min と、同じ1000外乱での対応比較。使い方: python verify_lam.py <code> <results>"""
import sys,json,os
CODE,RES=sys.argv[1:3];sys.argv=sys.argv[:1];sys.path.insert(0,CODE);OUT=os.path.dirname(os.path.abspath(__file__))
import numpy as np
from scipy import stats
import hopt512 as M, hshape as S
p=dict(np.load(OUT+'/rerun_lam_phases.npz'));old=np.load(RES+'/hopt_cap_ms_phases.npz')
p.update({'focus':M.base,'old_lam_sq_xy4':old['lam_sq_xy4'],'old_dU_pert0':old['dU_pert0']})
hold={};out={}
for k in('focus','old_lam_sq_xy4','focus_track','sq_xy4_track','old_dU_pert0'):
    U,pa=M.full(p[k]);a=min(.9,.3*M.PMAX/float(pa.max()));i=S.analyze(U,M.Zg,a,M.n,near_mm=3.)
    T=M.simulate(a*a*U+M.MG*M.Zg,i['idx'],M.dr0,M.v0);hold[k]=T>=1
    c=M.TGT+np.array(i['pos_mm'])*1e-3;h=2.5e-4;ax=np.arange(-8,9)*h
    X,Y,Z=np.meshgrid(*[ax+q for q in c],indexing='ij');t,dt=S.transfer(M.arr,np.stack([X,Y,Z],-1).reshape(-1,3))
    Uf=a*a*S.u_ac(t,dt,p[k])[0].reshape(17,17,17)+M.MG*Z
    core=Uf[5:12,5:12,5:12];j=tuple(np.array(np.unravel_index(core.argmin(),core.shape))+5)
    ev=np.linalg.eigvalsh(S.hessian(Uf,j,h))/M.MG*1e-3
    out[k]=dict(a=a,kappa=i['lam_min'],kappa_025mm=float(ev[0]),eig=ev.tolist(),dU=i['dU_mm'],capped=i['capped'],ret=float(hold[k].mean()));print(k,out[k],flush=True)
for a,b in(('focus_track','focus'),('focus_track','old_lam_sq_xy4'),('old_dU_pert0','focus_track'),('old_dU_pert0','sq_xy4_track')):
    x,y=hold[a],hold[b];n1,n2=int((x&~y).sum()),int((~x&y).sum());out[a+' vs '+b]=[n1,n2,stats.binomtest(n1,n1+n2).pvalue];print(a,'vs',b,out[a+' vs '+b])
json.dump(out,open(OUT+'/verify_lam.json','w'),indent=1)
