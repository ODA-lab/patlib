"""Letter 図1〜4の作り直し: 「ΔU/mg」→「ΔU/(mg)」、図1は経路の鞍点より先を破線に。
もとは letter_kappa_pen_20261217/make_figs_pen.py（図1,3,4）と letter_fig2_20261217/make_fig2.py（図2）。サイズ・色・データは同じ。"""
import json,heapq,sys,os,glob,numpy as np,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
from scipy.stats import spearmanr
O=os.path.dirname(os.path.abspath(__file__))+"/";P="/Users/kawazap/patlib/outputs/letter_kappa_pen_20261217/fig_data/";R2="/Users/kawazap/patlib/outputs/letter_review2_20261218/"
sys.path.insert(0,R2);import lib
[_fm.fontManager.addfont(f) for f in glob.glob('/Applications/OpenSCAD-2021.01.app/Contents/Resources/fonts/Liberation-2.00.1/ttf/LiberationSerif*.ttf')]
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif"],"mathtext.fontset":"stix",
  "font.size":8,"axes.linewidth":0.6,"xtick.major.width":0.6,"ytick.major.width":0.6,"xtick.direction":"in","ytick.direction":"in"})
cm=1/2.54;BLUE="#1f5fa8";ORANGE="#d9822b";RED="#c0392b"
def save(fig,name):
    for e in("pdf","eps"):fig.savefig(O+name+"."+e)
    fig.savefig(O+name+".png",dpi=200);plt.close(fig)
def flood_path(U,start):
    n=U.shape[0];best=np.full(U.shape,np.inf);par={};seen=np.zeros(U.shape,bool);pq=[(U[start],start)];best[start]=U[start]
    while pq:
        lev,c=heapq.heappop(pq)
        if seen[c]:continue
        seen[c]=True
        if min(c)==0 or max(c)==n-1:
            path=[c]
            while path[-1]!=start:path.append(par[path[-1]])
            return lev,path[::-1]
        for d in((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
            q=(c[0]+d[0],c[1]+d[1],c[2]+d[2])
            if seen[q]:continue
            nl=max(lev,U[q])
            if nl<best[q]:best[q]=nl;par[q]=c;heapq.heappush(pq,(nl,q))
# Fig 1
cm_b=matplotlib.colormaps["Blues_r"].copy();cm_b.set_bad("white")
d=json.load(open(P+"hbasin_fig.json"));F=np.load(R2+"fields.npz");J=json.load(open(R2+"fields.json"));N=json.load(open(R2+"review2.json"))["nominal"]
MG=J["mass"]*lib.G;Z=np.broadcast_to((np.linspace(-.01,.01,41)+.12)[None,None,:],(41,41,41))
names={"f":"(a) Single focus","l":r"(b) Max $\kappa_{\min}$","d":r"(c) Max $\Delta U$"};meta={m["p"]:m for m in d["meta"]}
fig,axs=plt.subplots(1,3,figsize=(12.5*cm,4.6*cm),sharey=True,constrained_layout=True)
for ax,k,fk in zip(axs,"fld",("focus","kappa","dU")):
    g=np.full((41,41),np.nan)
    for c in d["cells"]:
        if c["p"]==k:g[int(round(c["z"]/0.5))+20,int(round(c["y"]/0.5))+20]=c["r"]
    rgb=cm_b(np.clip(np.nan_to_num(g,nan=0)/1.15,0,1))[...,:3];rgb[np.isnan(g)]=1.0
    ax.imshow(rgb,origin="lower",extent=[-10.25,10.25,-10.25,10.25],interpolation="nearest")
    U=N[fk]["a"]**2*F[fk]+MG*Z;lev,path=flood_path(U,tuple(N[fk]["c"]));i=max(range(len(path)),key=lambda j:U[path[j]])
    yz=lambda q:[((p[1]-20)*.5,(p[2]-20)*.5) for p in q]
    sub=yz(path[::2]+[path[-1]]);old=[(q["y"],q["z"]) for q in d["path"] if q["p"]==k];assert sub==old,(k,"経路が今の図と違う")
    sad=[q for q in d["pts"] if q["p"]==k and q["kind"]=="saddle"][0];assert yz([path[i]])[0]==(sad["y"],sad["z"]),(k,"鞍点が今の図と違う")
    a=yz([p for j,p in enumerate(path) if j%2==0 and j<i]+[path[i]]);b=yz([path[i]]+[p for j,p in enumerate(path) if j>i and (j%2==0 or j==len(path)-1)])
    ax.plot(*zip(*a),"k-",lw=0.9);ax.plot(*zip(*b),"k",ls=(0,(2.2,1.6)),lw=0.9)
    for q in d["pts"]:
        if q["p"]!=k:continue
        if q["kind"]=="min":ax.plot(q["y"],q["z"],"ko",ms=3)
        else:ax.plot(q["y"],q["z"],"D",color=RED,ms=3.5)
    m=meta[k];ax.set_title(names[k],fontsize=8,loc="left")
    ax.text(-9.5,8.3,r"$\Delta U/(mg)$ = %.1f mm" "\n" r"$\kappa_{\min}$ = %.2f mm$^{-1}$" "\n" "retention %.1f%%"%(m["dU"],m["lam"],m["hold"]),fontsize=6.5,va="top")
    ax.set_xlim(-10,10);ax.set_ylim(-10,10);ax.set_xticks([-10,0,10]);ax.set_yticks([-10,0,10]);ax.set_aspect("equal");ax.set_xlabel("$y$ (mm)")
    print("fig1",k,"path",len(path),"saddle at",i,"dashed points",len(b))
axs[0].set_ylabel("$z$ (mm)");save(fig,"ch5_letter_fig1")
# Fig 2
r=[(x["s"],x["eq"]["dU_mm"],x["eq"]["hold_rate"]*100) for x in json.load(open(P+"htraj.json"))["rows"] if x.get("eq")];rho=spearmanr([a[1] for a in r],[a[2] for a in r])[0]
fig,ax=plt.subplots(figsize=(6.5*cm,4.8*cm),constrained_layout=True)
ax.scatter([a[1] for a in r if a[0]],[a[2] for a in r if a[0]],s=8,c="0.55",lw=0)
f=[a for a in r if a[0]==0][0];ax.scatter([f[1]],[f[2]],s=18,c=BLUE,zorder=3)
ax.annotate("single focus",(f[1],f[2]),(2.7,70),fontsize=6.5,color=BLUE,arrowprops=dict(arrowstyle="-",color=BLUE,lw=0.5))
ax.set_xscale("log");ax.set_xlim(2.5,15);ax.set_xticks([3,5,10]);ax.set_xticklabels(["3","5","10"]);ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter());ax.set_ylim(30,80)
ax.set_xlabel(r"Escape barrier $\Delta U/(mg)$ (mm)");ax.set_ylabel("Retention (%)")
ax.text(0.97,0.05,r"Spearman's $\rho$ = %.2f"%rho,transform=ax.transAxes,ha="right",fontsize=6.5);save(fig,"ch5_letter_fig2")
# Fig 4（ファイル名は fig3）
E=json.load(open(P+"hopt_cap_ms.json"));C=json.load(open(P+"hopt_cap.json"));R={"focus":C["focus"],"dU_focus":C["dU_k3.0_focus"]};R.update(E)
fig,axs=plt.subplots(1,2,figsize=(12.5*cm,4.6*cm),sharey=True,constrained_layout=True)
bestL=max([k for k in R if k.startswith("lam")],key=lambda k:R[k]["lam_min"]);bestD=max([k for k in R if k.startswith("dU")],key=lambda k:R[k]["dU_mm"])
for ax,key,lab in((axs[0],"lam_min",r"Local stiffness $\kappa_{\min}$ (mm$^{-1}$)"),(axs[1],"dU_mm",r"Escape barrier $\Delta U/(mg)$ (mm)")):
    for k,v in R.items():
        col="k" if k=="focus" else (ORANGE if k.startswith("lam") else BLUE);mk="s" if k=="focus" else ("^" if k.startswith("lam") else "o")
        ax.scatter(v[key],v["hold_rate"]*100,c=col,marker=mk,s=14,zorder=3,lw=0)
        if k in(bestL,bestD):ax.scatter(v[key],v["hold_rate"]*100,s=70,facecolors="none",edgecolors=col,lw=0.8)
    rho=spearmanr([v[key] for v in R.values()],[v["hold_rate"] for v in R.values()])[0]
    ax.set_xlabel(lab);ax.text(0.97,0.05,r"$\rho = %.2f$"%rho,transform=ax.transAxes,ha="right",fontsize=7)
axs[0].set_ylabel("Retention (%)");axs[0].set_ylim(45,90);axs[0].set_title("(a)",loc="left",fontsize=8);axs[1].set_title("(b)",loc="left",fontsize=8)
from matplotlib.lines import Line2D
h=[Line2D([],[],ls="",marker="s",c="k",ms=4,label="single focus"),Line2D([],[],ls="",marker="^",c=ORANGE,ms=4,label=r"$\kappa_{\min}$-optimized"),Line2D([],[],ls="",marker="o",c=BLUE,ms=4,label=r"$\Delta U$-optimized")]
axs[1].legend(handles=h,fontsize=6.5,loc="upper left",frameon=False);save(fig,"ch5_letter_fig3");print(bestL,bestD)
# Fig 3（ファイル名は fig3traj）
tj=json.load(open(P+"htraj_fig.json"));fig,axs=plt.subplots(1,2,figsize=(12.5*cm,5.0*cm),sharey=True,constrained_layout=True)
for ax,s,tag in zip(axs,("134","265"),("(a)","(b)")):
    D=tj[s];g=np.full((61,61),np.nan)
    for y,z,rr in D["cells"]:
        iy,iz=int(round(y/0.5))+30,int(round(z/0.5))+30
        if 0<=iy<61 and 0<=iz<61:g[iz,iy]=rr
    rgb=cm_b(np.clip(np.nan_to_num(g,nan=0)/1.15,0,1))[...,:3];rgb[np.isnan(g)]=1.0
    ax.imshow(rgb,origin="lower",extent=[-15.25,15.25,-15.25,15.25],interpolation="nearest")
    for want in(False,True):
        for p,e in zip(D["paths"],D["escaped"]):
            if e!=want:continue
            p=np.array(p);ax.plot(p[:,1],p[:,2],"-",color=RED if e else "0.62",lw=0.5 if e else 0.25)
    ax.plot(0,0,"ko",ms=3);ax.plot(D["saddle"][1],D["saddle"][2],"D",color=RED,ms=3.5,mec="k",mew=0.3)
    ax.set_title(r"%s $\Delta U/(mg)$ = %.1f mm, %d of %d escaped"%(tag,D["dU"],D["n_out"],len(D["escaped"])),fontsize=8,loc="left")
    ax.set_xlim(-10,10);ax.set_ylim(-12,6);ax.set_aspect("equal");ax.set_xlabel(r"$y-y_{\min}$ (mm)")
axs[0].set_ylabel(r"$z-z_{\min}$ (mm)");save(fig,"ch5_letter_fig3traj")
