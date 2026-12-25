"""ΔU・λ_min の勾配（鞍点・極小点を固定して自動微分）と、真の値の中心差分との比較（a=0.3 固定）."""
import json, numpy as np, jax.numpy as jnp
import hopt512 as M
A = 0.3; rng = np.random.default_rng(5)
caps = dict(np.load("hopt_cap_phases.npz"))
phs = {"focus": M.base, "dU_k1.5": caps["dU_k1.5_focus"], "pert": M.base + rng.standard_normal(512) * 0.3}
def truth(ph):
    Uac, _ = M.full(ph); r = M.analyze(Uac, M.Zg, A, M.n, near_mm=3.0); return r
out = {}
for name, ph in phs.items():
    r = truth(ph); c = np.array(r["idx"]); s = c + np.round(np.array(r["escape_vec_mm"]) / 0.5).astype(int)
    _, pabs = M.full(ph); Tp = jnp.asarray(M.T[np.argsort(pabs.ravel())[-50:]] * 0)  # 音圧ペナルティは除外
    ids = [M.lin(c), M.lin(s)]
    gd = -np.asarray(M.g_dU(jnp.asarray(ph, jnp.float32), jnp.asarray(M.T[ids]), jnp.asarray(M.dT[ids]), Tp))
    ids2 = [M.lin(c + o) for o in M.STENCIL]
    gl = -np.asarray(M.g_lam(jnp.asarray(ph, jnp.float32), jnp.asarray(M.T[ids2]), jnp.asarray(M.dT[ids2]), Tp))
    rows = []
    for j in range(6):
        d = rng.standard_normal(512); d /= np.linalg.norm(d)
        for eps in (3e-3,):
            rp, rm = truth(ph + eps * d), truth(ph - eps * d)
            fd_dU = (rp["dU_mm"] - rm["dU_mm"]) / (2 * eps); fd_l = (rp["lam_min"] - rm["lam_min"]) / (2 * eps)
            same = rp["idx"] == rm["idx"] == r["idx"] and rp["escape_vec_mm"] == rm["escape_vec_mm"] == r["escape_vec_mm"]
            rows.append(dict(ad_dU=float(gd @ d), fd_dU=fd_dU, ad_lam=float(gl @ d), fd_lam=fd_l, same_points=bool(same)))
    out[name] = rows
    for x in rows: print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()}, flush=True)
json.dump(out, open("hgradcheck.json", "w"))
