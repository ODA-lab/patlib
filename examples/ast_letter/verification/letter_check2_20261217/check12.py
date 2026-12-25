"""(1) 59音場の相関 (2) 最適化の反復回数。使い方: python check12.py <results フォルダ>"""
import json,sys,numpy as np
from scipy import stats
P=sys.argv[1]+'/'
e=[r['eq'] for r in json.load(open(P+'htraj.json'))['rows']]
s=[x for x in e if round(x['lam_min'],3)==1.0]
out={}
for n,q in(('all',e),('kappa=1.000',s)):
    r,p=stats.spearmanr([x['dU_mm'] for x in q],[x['hold_rate'] for x in q]);out[n]=dict(n=len(q),rho=r,p=p,ret=[min(x['hold_rate'] for x in q),max(x['hold_rate'] for x in q)]);print(n,out[n])
C=json.load(open(P+'hopt_cap.json'));E=json.load(open(P+'hopt_cap_ms.json'))
R={'dU_k3.0_focus':C['dU_k3.0_focus'],**E};out['iter']={}
for k,v in R.items():
    key='dU' if k.startswith('dU') else 'lam';fin=v['dU_mm' if key=='dU' else 'lam_min']
    best=None
    for i,h in enumerate(v['hist']):
        if h and h['out']<=1.001 and (best is None or h[key]>best[1]):best=(i,h[key])
    hh=[h[key] for h in v['hist'] if h]
    out['iter'][k]=dict(n_iter=len(v['hist']),failed=sum(h is None for h in v['hist']),best_iter_1based=best[0]+1,best=best[1],saved=fin,last=hh[-1]);print(k,out['iter'][k])
json.dump(out,open(__file__.replace('check12.py','check12.json'),'w'),indent=1)
