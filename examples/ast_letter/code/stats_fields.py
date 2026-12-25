"""Numbers in Sects. 3.1-3.3 recomputed from the saved results (hshape.json, hopt_cap.json, hopt_cap_ms.json)."""
import json, numpy as np
from scipy import stats

hs = json.load(open("hshape.json"))
ok = [x for x in hs if x.get("eq") and abs(x["eq"]["lam_min"] - 1) <= 0.1]
dU = np.array([x["eq"]["dU_mm"] for x in ok])
below = sum(1 for x in ok if x["eq"]["escape_vec_mm"][2] < 0)
capped = sum(1 for x in ok if x["eq"]["capped"])
print(f"fields generated {len(hs)}, reached kappa=1+-10%: {len(ok)} (modes {sum(x['kind']=='modes' for x in ok)}, noise {sum(x['kind']=='noise' for x in ok)})")
print(f"dU/mg range {dU.min():.2f}-{dU.max():.2f} mm, single focus {hs[0]['eq']['dU_mm']:.2f}; saddle below minimum {below}/{len(ok)}; capped {capped}")
pf = hs[0]["p_max_a1"] * hs[0]["a_eq"]
sub = [x for x in ok if np.linalg.norm(x["eq"]["pos_mm"]) <= 3.0 and x["p_max_a1"] * x["a_eq"] <= 1.1 * pf]
d2 = np.array([x["eq"]["dU_mm"] for x in sub])
print(f"subset (min within 3 mm, peak <= 1.1 x single focus): {len(sub)}, dU {d2.min():.2f}-{d2.max():.2f} mm")
for kind in ("modes", "noise"):
    d = np.array([x["eq"]["dU_mm"] for x in ok if x["kind"] == kind]); print(f"  {kind}: dU {d.min():.2f}-{d.max():.2f} mm")

C = json.load(open("hopt_cap.json")); E = json.load(open("hopt_cap_ms.json"))
R = {"focus": C["focus"], "dU_k3.0_focus": C["dU_k3.0_focus"]}; R.update(E)
print("\n%-16s %6s %7s %7s %7s %7s %7s" % ("pattern", "a", "kappa", "dU/mg", "ret%", "peak", "outside"))
for k, v in R.items():
    print("%-16s %6.3f %7.2f %7.2f %7.1f %7.3f %7.3f" % (k, v["a"], v["lam_min"], v["dU_mm"], v["hold_rate"]*100, v.get("loc_ratio", 1), v.get("out_ratio_fine", np.nan)))
ret = np.array([v["hold_rate"] for v in R.values()])
print("\nSpearman over %d patterns: dU %.2f, kappa %.2f" % (len(R), stats.spearmanr([v["dU_mm"] for v in R.values()], ret)[0],
      stats.spearmanr([v["lam_min"] for v in R.values()], ret)[0]))
bl = max([k for k in R if k.startswith("lam")], key=lambda k: R[k]["lam_min"]); bd = max([k for k in R if k.startswith("dU")], key=lambda k: R[k]["dU_mm"])
def sign(a, b):
    a, b = np.array(R[a]["hold"]), np.array(R[b]["hold"]); n1, n2 = int((a & ~b).sum()), int((~a & b).sum())
    return n1, n2, stats.binomtest(n1, n1 + n2).pvalue if n1 + n2 else 1.0
for a, b in ((bd, "focus"), (bl, "focus"), (bd, bl)):
    n1, n2, p = sign(a, b); print(f"sign test {a} vs {b}: {n1}:{n2}, p={p:.2g}")
print("drive ratio of dU-optimized patterns:", [round(R[k]['a']/0.3, 2) for k in R if k.startswith('dU') and R[k]['dU_mm'] > 15])
