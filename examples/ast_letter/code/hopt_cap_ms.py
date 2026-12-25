"""k=3 制約下での多点スタート（λ_min 最適の局所解依存の確認、ΔU 側も一部）."""
import json, time, numpy as np
import hopt_cap as C
import hopt512 as M
from hgs_sweep_lib import gs_rand
T0 = M.TGT; rng = np.random.default_rng(11)
sq = lambda d, pl: [T0 + np.array(o) for o in ([(0, s1*d, s2*d) for s1 in (1,-1) for s2 in (1,-1)] if pl == "yz" else [(s1*d, s2*d, 0) for s1 in (1,-1) for s2 in (1,-1)])]
inits = {
  "focus": M.base,
  "ring6_4": gs_rand([T0 + np.array((0, 4e-3*np.cos(t), 4e-3*np.sin(t))) for t in np.deg2rad(np.arange(0, 360, 60))]),
  "sq_yz3": gs_rand(sq(3e-3, "yz")), "sq_xy4": gs_rand(sq(4e-3, "xy")),
  "tri_down4": gs_rand([T0 + np.array((0, 4e-3*np.cos(t), 4e-3*np.sin(t))) for t in np.deg2rad([270, 30, 150])]),
}
for i in range(3):
    inits[f"pert{i}"] = M.base + rng.standard_normal(512) * 0.5
jobs = [("lam", k) for k in inits] + [("dU", k) for k in ("ring6_4", "sq_yz3", "pert0", "pert1")]
res = {}; phases = {}
t0 = time.time()
for kind, ini in jobs:
    name = f"{kind}_{ini}"
    b, h = C.optimize(kind, inits[ini], 3.0, iters=250, tag=name)
    if b is None: print(name, "none", flush=True); continue
    r = C.evaluate(b[1], 3.0); r["hist"] = h; res[name] = r; phases[name] = b[1]
    print(name, {x: (round(r[x], 3) if isinstance(r.get(x), float) else r.get(x)) for x in ("a", "lam_min", "dU_mm", "hold_rate", "out_ratio_fine")}, f"{time.time()-t0:.0f}s", flush=True)
    json.dump(res, open("hopt_cap_ms.json", "w")); np.savez("hopt_cap_ms_phases.npz", **phases)
print("done")
