"""Figures S1-S3 of the supplementary material."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif"], "mathtext.fontset": "stix", "font.size": 8,
                     "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in"})
cm = 1/2.54; O = "../figs/"; BLUE = "#1f5fa8"; ORANGE = "#d9822b"
# S1: kappa and dU against drive amplitude, single focus
A = json.load(open("asweep_focus.json")); a = np.array([float(k) for k in A])
k = np.array([A[s]["lam"] for s in A]); d = np.array([A[s]["dU"] for s in A])
fig, ax = plt.subplots(figsize=(8*cm, 5.5*cm), constrained_layout=True)
ax.plot(a, k/k[0], color=ORANGE, label=r"$\kappa_{\min}$"); ax.plot(a, d/d[0], color=BLUE, label=r"$\Delta U$")
ax.plot(a, (a/a[0])**2, "k:", lw=0.8, label=r"$\propto a^2$")
ax.set_xlabel("Drive amplitude $a$"); ax.set_ylabel("Value relative to $a=0.5$"); ax.invert_xaxis(); ax.legend(frameon=False)
fig.savefig(O+"figS1.pdf"); fig.savefig(O+"figS1.eps")
# S2: dU of the 241 fields with equal kappa, by perturbation type
hs = json.load(open("hshape.json")); ok = [x for x in hs if x.get("eq") and abs(x["eq"]["lam_min"]-1) <= 0.1]
bins = np.logspace(np.log10(2.5), np.log10(15), 26)
fig, ax = plt.subplots(figsize=(8*cm, 5.5*cm), constrained_layout=True)
ax.hist([[x["eq"]["dU_mm"] for x in ok if x["kind"] == kd] for kd in ("modes", "noise")], bins=bins, stacked=True,
        color=[BLUE, "0.6"], label=["low-order modes", "per-element noise"])
ax.axvline(hs[0]["eq"]["dU_mm"], color="k", lw=0.8); ax.text(hs[0]["eq"]["dU_mm"]*1.04, ax.get_ylim()[1]*0.55, "single\nfocus", fontsize=7)
ax.set_xscale("log"); ax.set_xticks([3, 5, 10]); ax.set_xticklabels(["3", "5", "10"]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel(r"$\Delta U/mg$ (mm)"); ax.set_ylabel("Number of fields"); ax.legend(frameon=False, fontsize=7, loc="upper right")
fig.savefig(O+"figS2.pdf"); fig.savefig(O+"figS2.eps")
# S3: retention at fixed drive a = 0.3 against kappa and dU
rows = json.load(open("htraj.json"))["rows"]; fx = [r["fix"] for r in rows if r.get("fix")]
fig, axs = plt.subplots(1, 2, figsize=(12.5*cm, 5*cm), sharey=True, constrained_layout=True)
for ax, key, lab in ((axs[0], "lam_min", r"$\kappa_{\min}$ (mm$^{-1}$)"), (axs[1], "dU_mm", r"$\Delta U/mg$ (mm)")):
    ax.scatter([f[key] for f in fx], [f["hold_rate"]*100 for f in fx], s=8, c="0.4", lw=0); ax.set_xscale("log"); ax.set_xlabel(lab)
from matplotlib.ticker import FixedLocator, NullFormatter
axs[0].xaxis.set_major_locator(FixedLocator([0.1,0.2,0.5,1])); axs[0].set_xticklabels(["0.1","0.2","0.5","1"]); axs[0].xaxis.set_minor_formatter(NullFormatter())
axs[0].set_ylabel("Retention (%)"); axs[0].set_title("(a)", loc="left", fontsize=8); axs[1].set_title("(b)", loc="left", fontsize=8)
fig.savefig(O+"figS3.pdf"); fig.savefig(O+"figS3.eps")
