"""積分時間 3 s・5 s の保持率（3音場、1000通り）と、61音場の 3 s での相関（200通り）。使い方: python run_time.py <results> <pen_dir>"""
import sys,os,json,time,numpy as np
from multiprocessing import Pool
from scipy import stats
import lib,run
def job(t):
    key,a,idx,p42,tmax=t;U=a*a*run.F[key]+run.MG*run.Z;dr,v=(run.dr42,run.v42) if p42 else (run.dr7,run.v7)
    al,r,_=lib.sim(U,tuple(idx),dr,v,run.m,run.R,tmax=tmax);return dict(key=key,tmax=tmax,ret=float(al.mean()),hold=al.tolist())
if __name__=='__main__':
    RES,PEN=sys.argv[1:3];t0=time.time();rows=json.load(open(RES+'/htraj.json'))['rows'];N=json.load(open(run.OUT+'/review2.json'))['nominal']
    T=[(k,N[k]['a'],N[k]['c'],False,tm) for k in N for tm in(1.,3.,5.)]+[(f"f61|{r['s']}",r['eq']['a'],r['eq']['idx'],True,3.) for r in rows]
    with Pool(14,initializer=run.init) as p:R=p.map(job,T,chunksize=1)
    res={'three':{k:{str(r['tmax']):r['ret'] for r in R if r['key']==k} for k in N}};H={(r['key'],r['tmax']):np.array(r['hold'],float) for r in R if '|' not in r['key']}
    g=np.random.default_rng(1);ix=g.integers(0,1000,(10000,1000))
    for tm in(3.,5.):
        for a,b in(('dU','focus'),('dU','kappa'),('kappa','focus')):
            d=H[a,tm]-H[b,tm];res['three'][f'{a}-{b}@{tm}']=dict(diff=float(d.mean()),ci=np.percentile(d[ix].mean(1),[2.5,97.5]).tolist(),only=[int((d>0).sum()),int((d<0).sum())])
    f={int(r['key'].split('|')[1]):r['ret'] for r in R if '|' in r['key']};dU=np.array([r['eq']['dU_mm'] for r in rows]);r1=np.array([r['eq']['hold_rate'] for r in rows]);r3=np.array([f[r['s']] for r in rows])
    gb=np.random.default_rng(2);b=[stats.spearmanr(dU[i],r3[i])[0] for i in gb.integers(0,61,(10000,61))]
    res['f61_3s']=dict(rho=float(stats.spearmanr(dU,r3)[0]),ci=np.percentile(b,[2.5,97.5]).tolist(),ret_range=[float(r3.min()),float(r3.max())],rho_1s=float(stats.spearmanr(dU,r1)[0]),ret_focus=float(r3[0]))
    json.dump(res,open(run.OUT+'/review2_time.json','w'),indent=1);print(json.dumps(res),time.time()-t0)
