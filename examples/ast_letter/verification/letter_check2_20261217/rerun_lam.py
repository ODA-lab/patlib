"""κ_min 最適化の再実行（hopt_cap.py の目的関数・制約・評価をそのまま使用）。
orig : 元の処理（極小が目標3 mm以内に無い → 最良点へ戻し lr 半減、lr<1e-4 で停止）
cap3 : 半減は3回まで。以後も最良点へ戻すが lr は据え置き
track: 戻さず半減もしない。極小点を6 mm以内で追跡して300回（採用は3 mm以内かつ制約内のみ）
使い方: python rerun_lam.py <code フォルダ>"""
import sys,json,time,os
CODE=sys.argv[1]; sys.argv=sys.argv[:1]; sys.path.insert(0,CODE)
OUT=os.path.dirname(os.path.abspath(__file__))
import numpy as np, jax.numpy as jnp
import hopt_cap as C, hopt512 as M
from hgs_sweep_lib import gs_rand
K=3.0
def run(ph0,mode,iters=300,lr=0.03):
    ph=ph0.copy();m=np.zeros_like(ph);v=np.zeros_like(ph);step=0;best=None;hist=[];halv=0;back=0
    for it in range(1,iters+1):
        Uac,pabs,a,i3,pout=C.state(ph,K)
        i6=M.analyze(Uac,M.Zg,a,M.n,near_mm=6.0)
        row=dict(it=it,a=a,out=a*pout/C.PREF,lr=lr,in3=i3 is not None,lam=i6 and i6['lam_min'],dU=i6 and i6['dU_mm'],pos=i6 and i6['pos_mm']);hist.append(row)
        info=i3 if mode!='track' else (i3 or i6)
        if info is None:
            back+=1;ph=(best[1] if best else ph0).copy();m[:]=0;v[:]=0;step=0
            if mode=='orig' or (mode=='cap3' and halv<3): lr*=.5;halv+=1
            if mode=='orig' and lr<1e-4:break
            continue
        if i3 and row['out']<=1.001 and (best is None or i3['lam_min']>best[0]):best=(i3['lam_min'],ph.copy(),it)
        c=np.array(info['idx']);Tp=jnp.asarray(M.T[np.argsort(pabs.ravel())[-50:]])
        e=np.exp(1j*ph).astype(np.complex64);Tq=jnp.asarray(C.Tg[np.argsort(np.abs(C.Tg@e))[-50:]])
        ids=[M.lin(c+o) for o in M.STENCIL]
        g=np.asarray(C.g_lam(jnp.asarray(ph,jnp.float32),jnp.asarray(M.T[ids]),jnp.asarray(M.dT[ids]),Tp,Tq,K))
        step+=1;m=.9*m+.1*g;v=.999*v+.001*g*g
        ph=ph-lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
    return best,hist,halv,back
T0=M.TGT;sq=[T0+np.array((s1*4e-3,s2*4e-3,0)) for s1 in(1,-1) for s2 in(1,-1)]
res={};phs={};sqp=gs_rand(sq)
for name,ph0,mode in(('focus_orig',M.base,'orig'),('focus_cap3',M.base,'cap3'),('focus_track',M.base,'track'),('sq_xy4_track',sqp,'track')):
    t=time.time();b,h,hv,bk=run(ph0,mode);r=C.evaluate(b[1],K);r.pop('hold')
    res[name]=dict(r,n_iter=len(h),best_iter=b[2],halvings=hv,restarts=bk,out3=sum(not x['in3'] for x in h),hist=h);phs[name]=b[1]
    print(name,{k:res[name][k] for k in('lam_min','dU_mm','hold_rate','a','pos_mm','out_ratio_fine','loc_ratio','n_iter','best_iter','halvings','restarts','out3')},round(time.time()-t),'s',flush=True)
    print('  out-of-3mm:',[(x['it'],x['pos'],x['lam'] and round(x['lam'],2)) for x in h if not x['in3']][:6],flush=True)
    print('  trace:',[(x['it'],x['lam'] and round(x['lam'],3),round(x['a'],3),x['pos'],round(x['out'],3)) for x in h[:30:6]+h[49::50]],flush=True)
    json.dump(res,open(OUT+'/rerun_lam.json','w'));np.savez(OUT+'/rerun_lam_phases.npz',**phs)
