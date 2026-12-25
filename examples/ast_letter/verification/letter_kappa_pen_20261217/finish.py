"""8本の統合、14音場の集計、最良どうしの比較、領域外の音圧、図1用データ。使い方: python finish.py <code> <results>"""
import sys,os,json
CODE,RES=sys.argv[1:3];sys.argv=sys.argv[:1];sys.path.insert(0,CODE);OUT=os.path.dirname(os.path.abspath(__file__))
import numpy as np
from scipy import stats
order=['focus','ring6_4','sq_yz3','sq_xy4','tri_down4','pert0','pert1','pert2'];L={};Ph={}
for i in range(1,5):
    L.update(json.load(open(f'{OUT}/part{i}.json')));Ph.update(np.load(f'{OUT}/part{i}_phases.npz'))
L={'lam_'+k:L['lam_'+k] for k in order}
Cj=json.load(open(RES+'/hopt_cap.json'));E=json.load(open(RES+'/hopt_cap_ms.json'));old=dict(np.load(RES+'/hopt_cap_ms_phases.npz'))
D={k:v for k,v in E.items() if k.startswith('dU')}
R={'focus':Cj['focus'],'dU_focus':Cj['dU_k3.0_focus'],**L,**D};W=OUT+'/fig_data';os.makedirs(W,exist_ok=True)
json.dump({**L,**D},open(W+'/hopt_cap_ms.json','w'));np.savez(W+'/hopt_cap_ms_phases.npz',**{**Ph,**{k:old[k] for k in D}})
ret=[v['hold_rate'] for v in R.values()];st=dict(n=len(R))
for q in('dU_mm','lam_min'):st['rho_'+q]=float(stats.spearmanr([v[q] for v in R.values()],ret)[0])
bl=max(L,key=lambda k:L[k]['lam_min']);bd=max((k for k in R if k.startswith('dU')),key=lambda k:R[k]['dU_mm']);st['best']=[bl,bd]
for a,b in((bd,bl),(bl,'focus'),(bd,'focus')):
    x,y=np.array(R[a]['hold']),np.array(R[b]['hold']);n1,n2=int((x&~y).sum()),int((~x&y).sum());st[a+' vs '+b]=[n1,n2,float(stats.binomtest(n1,n1+n2).pvalue)]
import hopt_cap as C,hopt512 as M
for k,ph,a in((bl,Ph[bl],R[bl]['a']),(bd,old[bd],R[bd]['a']),('focus',M.base,.3)):
    for top in(40,400):
        v,wh=C.refine_max(ph,C.G,C.Tg,top=top);st[f'outside_0.4mm_{k}_top{top}']=[a*v/C.PREF,(np.asarray(wh)*1e3).round(1).tolist()]
    st[f'outside_2mm_{k}']=a*float(np.abs(C.Tg@np.exp(1j*ph).astype(np.complex64)).max())/C.PREF
json.dump(st,open(OUT+'/stats14.json','w'),indent=1);print(json.dumps(st,indent=1))
src=open(CODE+'/hbasin_fig.py').read().replace('lam_sq_xy4',bl).replace('dU_pert0',bd)
import shutil;[shutil.copy(RES+'/'+f,W) for f in('hopt_cap.json','hopt_cap_phases.npz','htraj.json','htraj_fig.json')]
os.chdir(W);exec(compile(src,'hbasin_fig','exec'))
