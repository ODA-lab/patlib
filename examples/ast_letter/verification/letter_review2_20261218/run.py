"""段階2: 駆動の掃引、誤差への強さ、距離で数えた保持、61音場、統計。使い方: python run.py <results> <pen_dir>"""
import sys,os,json,time,numpy as np
from multiprocessing import Pool
from scipy import stats
import lib
OUT=os.path.dirname(os.path.abspath(__file__));MG=None
def init():
    global F,J,Z,MG,m,R,dr7,v7,dr42,v42
    F=np.load(OUT+'/fields.npz');J=json.load(open(OUT+'/fields.json'));m=J['mass'];R=J['radius'];MG=m*lib.G
    ax=np.linspace(-.01,.01,41)+.12;Z=np.broadcast_to(ax[None,None,:],(41,41,41))
    g=np.random.default_rng(7);dr7=g.standard_normal((1000,3))*1e-3;v7=g.standard_normal((1000,3))*.1
    g=np.random.default_rng(42);dr42=g.standard_normal((200,3))*1e-3;v42=g.standard_normal((200,3))*.1
def job(t):
    key,a,opt=t;U=a*a*F[key]+MG*Z;M=lib.metrics(U,MG,**opt.get('m',{}))
    out=dict(key=key,a=a,tag=opt.get('tag'),pmax=a*J['pmax_a1'][key])
    if M is None:
        M6=lib.metrics(U,MG,near=20.);out['none']=True;out['nearest_min_any']=M6 and M6['pos'];return out
    out.update(M);dr,v=(dr42,v42) if opt.get('p42') else (dr7,v7);al,r,dmax=lib.sim(U,M['c'],dr,v,m,R);out['hold']=al.tolist();out['ret']=float(al.mean())
    if opt.get('detail'):
        c=np.array(M['c']);dm=np.linalg.norm(r/lib.H-c,axis=1)*.5;dt=np.linalg.norm(r/lib.H-20,axis=1)*.5
        out['dist']={f'{w}_{d}mm':float((al&(x<=d)).mean()) for w,x in(('final_from_min',dm),('final_from_target',dt),('always_from_min',dmax*1e3)) for d in(1,2)}
        out['dist']['median_final_from_min_retained']=float(np.median(dm[al]))
    if opt.get('wells'):
        w=lib.descend(U,r[al]);s=lib.descend(U,np.array(M['c'])*lib.H+dr);out['n_ret']=int(al.sum());out['other']=int(sum(x!=M['c'] for x in w));out['edge']=int(sum(x is None for x in w));out['start_other_all']=int(sum(x!=M['c'] for x in s))
    return out
if __name__=='__main__':
    RES,PEN=sys.argv[1:3];t0=time.time();init()
    rows=json.load(open(RES+'/htraj.json'))['rows'];hs=json.load(open(RES+'/hshape.json'))
    cj=json.load(open(RES+'/hopt_cap.json'));ms=json.load(open(RES+'/hopt_cap_ms.json'));p4=json.load(open(PEN+'/part4.json'))
    A0={'focus':.3,'kappa':p4['lam_pert2']['a'],'dU':ms['dU_pert0']['a']};orig={'focus':cj['focus'],'kappa':p4['lam_pert2'],'dU':ms['dU_pert0']}
    X=lambda k:dict(xpos=True) if k=='focus' else {}
    T=[(k,a,dict(tag='sweep',m=X(k))) for k in A0 for a in(.3,.45,.6,.75,.9,A0['dU'])]
    T+=[(k,A0[k],dict(tag='nominal',m=X(k),detail=True,wells=True)) for k in A0]
    T+=[(k,A0[k.split('|')[0]],dict(tag='err')) for k in F.files if k.count('|')==2]
    T+=[(f"f61|{r['s']}",r['eq']['a'],dict(tag='f61',p42=True,wells=True,m=dict(idx=r['eq']['idx']))) for r in rows]
    with Pool(14,initializer=init) as p:Rr=p.map(job,T,chunksize=1)
    print('sims',len(T),time.time()-t0,flush=True);res={};PREF=.3*J['pmax_a1']['focus'];res['ref']=dict(PREF_Pa_rms=PREF,pmax_focus_a1_Pa_rms=J['pmax_a1']['focus'],f1=J['f1'],f2=J['f2'],A0=A0)
    cl=lambda r:{k:v for k,v in r.items() if k!='hold'}
    # 1 掃引
    res['sweep']=[dict(cl(r),peak_ratio=r['pmax']/PREF,peak_kPa_rms=r['pmax']/1e3,peak_kPa_amp=r['pmax']*2**.5/1e3) for r in Rr if r['tag']=='sweep']
    # 名目（元の結果との照合、距離、井戸）
    N={r['key']:r for r in Rr if r['tag']=='nominal'};res['nominal']={k:dict(cl(r),mismatch_vs_original=int((np.array(r['hold'])!=np.array(orig[k]['hold'])).sum()),dist_min_from_target_mm=float(np.linalg.norm(r['pos']))) for k,r in N.items()}
    # 3 差の信頼区間（対応のあるブートストラップ、試行を1万回復元抽出）
    g=np.random.default_rng(1);ix=g.integers(0,1000,(10000,1000));res['diff_ci']={}
    for a,b in(('dU','focus'),('dU','kappa'),('kappa','focus')):
        d=np.array(N[a]['hold'],float)-np.array(N[b]['hold'],float);bs=d[ix].mean(1);res['diff_ci'][f'{a}-{b}']=dict(diff=float(d.mean()),ci=np.percentile(bs,[2.5,97.5]).tolist())
    # 4 誤差
    res['err']={}
    for k in A0:
        for c in('ph0.1','ph0.2','amp10','quant32'):
            q=[r for r in Rr if r['tag']=='err' and r['key'].startswith(f'{k}|{c}|')];ok=[r for r in q if not r.get('none')]
            res['err'][f'{k}|{c}']=dict(n=len(q),n_no_min_3mm=len(q)-len(ok),dU_mean=float(np.mean([r['dU'] for r in ok])),dU_min=float(np.min([r['dU'] for r in ok])),ret_mean=float(np.mean([r['ret'] for r in ok])),ret_min=float(np.min([r['ret'] for r in ok])),
                kappa_mean=float(np.mean([r['kappa'] for r in ok])),peak_ratio_mean=float(np.mean([r['pmax'] for r in ok])/PREF),peak_ratio_max=float(np.max([r['pmax'] for r in ok])/PREF),capped=int(sum(r['capped'] for r in ok)),nominal_dU=N[k]['dU'],nominal_ret=N[k]['ret'])
    # 2, 5 61音場
    f61={int(r['key'].split('|')[1]):r for r in Rr if r['tag']=='f61'};e=[r['eq'] for r in rows];S=[r['s'] for r in rows]
    res['f61_recheck']=dict(max_abs_ret_diff=float(max(abs(f61[s]['ret']-x['hold_rate']) for s,x in zip(S,e))),max_abs_dU_diff=float(max(abs(f61[s]['dU']-x['dU_mm']) for s,x in zip(S,e))),n_ret_total=sum(f61[s]['n_ret'] for s in S),other_total=sum(f61[s]['other'] for s in S),fields_with_other=sum(f61[s]['other']>0 for s in S),edge_total=sum(f61[s]['edge'] for s in S),start_other_total=sum(f61[s]['start_other_all'] for s in S))
    dU=np.array([x['dU_mm'] for x in e]);ret=np.array([x['hold_rate'] for x in e]);kap=np.array([x['lam_min'] for x in e]);dist=np.array([np.linalg.norm(x['pos_mm']) for x in e]);pk=np.array([x['a']*hs[s]['p_max_a1'] for s,x in zip(S,e)]);pk/=pk[S.index(0)]
    def boot(x,y,B=10000,seed=2):
        g=np.random.default_rng(seed);n=len(x);b=[stats.spearmanr(x[i],y[i])[0] for i in g.integers(0,n,(B,n))];return dict(n=n,rho=float(stats.spearmanr(x,y)[0]),p=float(stats.spearmanr(x,y)[1]),ci=np.nanpercentile(b,[2.5,97.5]).tolist())
    u=(dist<=3+1e-9)&(pk<=1.1);res['corr']=dict(all=boot(dU,ret),usable=boot(dU[u],ret[u]),n_within3=int((dist<=3+1e-9).sum()),n_peak_le_1p1=int((pk<=1.1).sum()),usable_dU_range=[float(dU[u].min()),float(dU[u].max())],usable_ret_range=[float(ret[u].min()),float(ret[u].max())],usable_kappa_rho=float(stats.spearmanr(kap[u],ret[u])[0]),peak_ratio_range_all=[float(pk.min()),float(pk.max())])
    def partial(x,y,z):
        rx=x-np.polyval(np.polyfit(z,x,1),z);ry=y-np.polyval(np.polyfit(z,y,1),z);return float(np.corrcoef(rx,ry)[0,1])
    rk=stats.rankdata;res['corr']['partial_spearman']=partial(rk(dU),rk(ret),rk(kap));res['corr']['partial_pearson']=partial(dU,ret,kap);res['corr']['pearson']=float(np.corrcoef(dU,ret)[0,1])
    json.dump(res,open(OUT+'/review2.json','w'),indent=1);json.dump([cl(r) for r in Rr],open(OUT+'/all_runs.json','w'))
    for r in res['sweep']:print(r['key'],r['a'],'none' if r.get('none') else (round(r['ret'],3),round(r['kappa'],3),round(r['dU'],2),r['pos'],r['capped']),round(r['peak_ratio'],3),round(r['peak_kPa_rms'],2),r.get('nearest_min_any'))
    for k in('ref','nominal','diff_ci','err','f61_recheck','corr'):print(k,json.dumps(res[k]))
    print('done',time.time()-t0)
