"""kappa_min and dU of the single focus for a = 0.5 ... 0.2 (Fig. S1). Output: asweep_focus.json."""
import sys, json, numpy as np
sys.argv = ["x", "0"]
import hopt512 as M
Uac, _ = M.full(M.base); out = {}
for a in np.round(np.linspace(0.5, 0.2, 31), 3):
    r = M.analyze(Uac, M.Zg, a, M.n, near_mm=6.0)
    out[str(a)] = None if r is None else dict(idx=list(map(int, r["idx"])), dU=r["dU_mm"], lam=r["lam_min"], esc=r["escape_vec_mm"])
json.dump(out, open("asweep_focus.json", "w"))
