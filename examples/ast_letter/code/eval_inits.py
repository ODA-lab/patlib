import json, numpy as np
import hopt_cap as C, hopt512 as M
from hgs_sweep_lib import gs_rand
T0 = M.TGT
sq = lambda d, pl: [T0 + np.array(o) for o in ([(0, s1*d, s2*d) for s1 in (1,-1) for s2 in (1,-1)] if pl == "yz" else [(s1*d, s2*d, 0) for s1 in (1,-1) for s2 in (1,-1)])]
inits = {"ring6_4": gs_rand([T0 + np.array((0, 4e-3*np.cos(t), 4e-3*np.sin(t))) for t in np.deg2rad(np.arange(0, 360, 60))]),
  "sq_yz3": gs_rand(sq(3e-3, "yz")), "sq_xy4": gs_rand(sq(4e-3, "xy")),
  "tri_down4": gs_rand([T0 + np.array((0, 4e-3*np.cos(t), 4e-3*np.sin(t))) for t in np.deg2rad([270, 30, 150])])}
out = {}
for k, ph in inits.items():
    r = C.evaluate(ph, 3.0); r.pop("hold", None); out[k] = r
    print(k, {x: (round(r[x], 3) if isinstance(r.get(x), float) else r.get(x)) for x in ("a", "lam_min", "dU_mm", "hold_rate", "pos_mm", "out_ratio_fine")}, flush=True)
json.dump(out, open("eval_inits.json", "w"))
