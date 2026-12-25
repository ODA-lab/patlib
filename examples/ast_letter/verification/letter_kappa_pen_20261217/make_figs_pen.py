import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
import glob as _g
[_fm.fontManager.addfont(f) for f in _g.glob('/Applications/OpenSCAD-2021.01.app/Contents/Resources/fonts/Liberation-2.00.1/ttf/LiberationSerif*.ttf')]
from matplotlib.patches import Rectangle
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif"],"mathtext.fontset":"stix",
  "font.size":8,"axes.linewidth":0.6,"xtick.major.width":0.6,"ytick.major.width":0.6,"xtick.direction":"in","ytick.direction":"in"})
cm=1/2.54; P="/Users/kawazap/patlib/outputs/letter_kappa_pen_20261217/fig_data/"; O="/Users/kawazap/patlib/outputs/letter_kappa_pen_20261217/figs/"
BLUE="#1f5fa8"; ORANGE="#d9822b"; RED="#c0392b"
# Fig 1
cm_b=matplotlib.colormaps["Blues_r"].copy(); cm_b.set_bad("white")
d=json.load(open(P+"hbasin_fig.json"))
names={"f":"(a) Single focus","l":r"(b) Max $\kappa_{\min}$","d":r"(c) Max $\Delta U$"}
meta={m["p"]:m for m in d["meta"]}
fig,axs=plt.subplots(1,3,figsize=(12.5*cm,4.6*cm),sharey=True,constrained_layout=True)
for ax,k in zip(axs,"fld"):
    g=np.full((41,41),np.nan)
    for c in d["cells"]:
        if c["p"]==k: g[int(round(c["z"]/0.5))+20,int(round(c["y"]/0.5))+20]=c["r"]
    rgb=cm_b(np.clip(np.nan_to_num(g,nan=0)/1.15,0,1))[...,:3]; rgb[np.isnan(g)]=1.0
    im=ax.imshow(rgb,origin="lower",extent=[-10.25,10.25,-10.25,10.25],interpolation="nearest")
    pth=[(q["y"],q["z"]) for q in d["path"] if q["p"]==k]
    ys,zs=zip(*pth); ax.plot(ys,zs,"k-",lw=0.9)
    for q in d["pts"]:
        if q["p"]!=k: continue
        if q["kind"]=="min": ax.plot(q["y"],q["z"],"ko",ms=3)
        else: ax.plot(q["y"],q["z"],"D",color=RED,ms=3.5)
    m=meta[k]
    ax.set_title(names[k],fontsize=8,loc="left")
    ax.text(-9.5,8.3,r"$\Delta U/mg$ = %.1f mm" "\n" r"$\kappa_{\min}$ = %.2f mm$^{-1}$" "\n" "retention %.1f%%"%(m["dU"],m["lam"],m["hold"]),fontsize=6.5,va="top")
    ax.set_xlim(-10,10); ax.set_ylim(-10,10); ax.set_xticks([-10,0,10]); ax.set_yticks([-10,0,10]); ax.set_aspect("equal")
    ax.set_xlabel("$y$ (mm)")
axs[0].set_ylabel("$z$ (mm)")
fig.savefig(O+"fig1.pdf"); fig.savefig(O+"fig1.eps"); fig.savefig(O+"fig1.png",dpi=200)
# Fig 2
t=json.load(open(P+"htraj.json"))["rows"]
r=[(x["s"],x["eq"]["dU_mm"],x["eq"]["hold_rate"]*100) for x in t if x.get("eq")]
fig,ax=plt.subplots(figsize=(6.5*cm,4.8*cm),constrained_layout=True)
ax.scatter([a[1] for a in r if a[0]],[a[2] for a in r if a[0]],s=8,c="0.55",lw=0)
f=[a for a in r if a[0]==0][0]; ax.scatter([f[1]],[f[2]],s=18,c=BLUE,zorder=3); ax.annotate("single focus",(f[1],f[2]),(2.7,70),fontsize=6.5,color=BLUE,arrowprops=dict(arrowstyle="-",color=BLUE,lw=0.5))
ax.set_xscale("log"); ax.set_xlim(2.5,15); ax.set_xticks([3,5,10]); ax.set_xticklabels(["3","5","10"]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_ylim(30,80)
ax.set_xlabel(r"Escape barrier $\Delta U/mg$ (mm)"); ax.set_ylabel("Retention (%)")
ax.text(0.97,0.05,r"$\kappa_{\min}$ = 1 mm$^{-1}$ for all; $\rho$ = %.2f"%__import__("scipy.stats").stats.spearmanr([a[1] for a in r],[a[2] for a in r])[0],transform=ax.transAxes,ha="right",fontsize=6.5)
fig.savefig(O+"fig2.pdf"); fig.savefig(O+"fig2.eps"); fig.savefig(O+"fig2.png",dpi=200)
# Fig 3
E=json.load(open(P+"hopt_cap_ms.json")); C=json.load(open(P+"hopt_cap.json"))
R={"focus":C["focus"],"dU_focus":C["dU_k3.0_focus"]}; R.update(E)
fig,axs=plt.subplots(1,2,figsize=(12.5*cm,4.6*cm),sharey=True,constrained_layout=True)
bestL=max([k for k in R if k.startswith("lam")],key=lambda k:R[k]["lam_min"]); bestD=max([k for k in R if k.startswith("dU")],key=lambda k:R[k]["dU_mm"])
for ax,key,lab,rho in ((axs[0],"lam_min",r"Local stiffness $\kappa_{\min}$ (mm$^{-1}$)",None),(axs[1],"dU_mm",r"Escape barrier $\Delta U/mg$ (mm)",None)):
    for k,v in R.items():
        col="k" if k=="focus" else (ORANGE if k.startswith("lam") else BLUE); mk="s" if k=="focus" else ("^" if k.startswith("lam") else "o")
        ax.scatter(v[key],v["hold_rate"]*100,c=col,marker=mk,s=14,zorder=3,lw=0)
        if k in (bestL,bestD): ax.scatter(v[key],v["hold_rate"]*100,s=70,facecolors="none",edgecolors=col,lw=0.8)
    from scipy.stats import spearmanr; rho=spearmanr([v[key] for v in R.values()],[v["hold_rate"] for v in R.values()])[0]
    ax.set_xlabel(lab); ax.text(0.97,0.05,r"$\rho = %.2f$"%rho,transform=ax.transAxes,ha="right",fontsize=7)
axs[0].set_ylabel("Retention (%)"); axs[0].set_ylim(45,90)
axs[0].set_title("(a)",loc="left",fontsize=8); axs[1].set_title("(b)",loc="left",fontsize=8)
from matplotlib.lines import Line2D
h=[Line2D([],[],ls="",marker="s",c="k",ms=4,label="single focus"),Line2D([],[],ls="",marker="^",c=ORANGE,ms=4,label=r"$\kappa_{\min}$-optimized"),Line2D([],[],ls="",marker="o",c=BLUE,ms=4,label=r"$\Delta U$-optimized")]
axs[1].legend(handles=h,fontsize=6.5,loc="upper left",frameon=False)
fig.savefig(O+"fig3.pdf"); fig.savefig(O+"fig3.eps"); fig.savefig(O+"fig3.png",dpi=200)
print(bestL,bestD)
# Fig (trajectories): same lambda_min, same perturbations
tj=json.load(open(P+"htraj_fig.json"))
fig,axs=plt.subplots(1,2,figsize=(12.5*cm,5.0*cm),sharey=True,constrained_layout=True)
for ax,s,tag in zip(axs,("134","265"),("(a)","(b)")):
    D=tj[s]; g=np.full((61,61),np.nan)
    for y,z,rr in D["cells"]:
        iy,iz=int(round(y/0.5))+30,int(round(z/0.5))+30
        if 0<=iy<61 and 0<=iz<61: g[iz,iy]=rr
    rgb=cm_b(np.clip(np.nan_to_num(g,nan=0)/1.15,0,1))[...,:3]; rgb[np.isnan(g)]=1.0
    ax.imshow(rgb,origin="lower",extent=[-15.25,15.25,-15.25,15.25],interpolation="nearest")
    for want in (False,True):
        for p,e in zip(D["paths"],D["escaped"]):
            if e!=want: continue
            p=np.array(p)
            ax.plot(p[:,1],p[:,2],"-",color=RED if e else "0.62",lw=0.5 if e else 0.25)
    ax.plot(0,0,"ko",ms=3); ax.plot(D["saddle"][1],D["saddle"][2],"D",color=RED,ms=3.5,mec="k",mew=0.3)
    ax.set_title(r"%s $\Delta U/mg$ = %.1f mm, %d of %d escaped"%(tag,D["dU"],D["n_out"],len(D["escaped"])),fontsize=8,loc="left")
    ax.set_xlim(-10,10); ax.set_ylim(-12,6); ax.set_aspect("equal"); ax.set_xlabel(r"$y-y_{\min}$ (mm)")
axs[0].set_ylabel(r"$z-z_{\min}$ (mm)")
fig.savefig(O+"fig3traj.pdf"); fig.savefig(O+"fig3traj.eps"); fig.savefig(O+"fig3traj.png",dpi=200)
