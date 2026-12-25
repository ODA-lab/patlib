"""λ_min の勾配の検算を倍精度で（極小点固定、19点の差分ヘッセ）."""
import numpy as np, jax.numpy as jnp
import hopt512 as M
A = 0.3; rng = np.random.default_rng(5)
caps = dict(np.load("hopt_cap_phases.npz"))
phs = {"dU_k1.5": caps["dU_k1.5_focus"], "pert": M.base + np.random.default_rng(5).standard_normal(512) * 0.3}
def lam64(ph, ids):
    e = np.exp(1j * ph.astype(np.float64))
    Ts = M.T[ids].astype(np.complex128); dTs = M.dT[ids].astype(np.complex128)
    p = Ts @ e; g = np.einsum("mnk,n->mk", dTs, e)
    U = A * A * (M.C1 * np.abs(p) ** 2 - M.C2 * np.sum(np.abs(g) ** 2, -1))
    c = U[0]; k = 1; d = {}
    for a in range(3): d[(a, 1)] = U[k]; d[(a, -1)] = U[k + 1]; k += 2
    Hm = np.zeros((3, 3))
    for a in range(3): Hm[a, a] = (d[(a, 1)] + d[(a, -1)] - 2 * c) / M.H ** 2
    for a in range(3):
        for b in range(a + 1, 3):
            Hm[a, b] = Hm[b, a] = (U[k] + U[k + 3] - U[k + 1] - U[k + 2]) / (4 * M.H ** 2); k += 4
    return np.linalg.eigvalsh(Hm)[0] / M.MG * 1e-3
for name, ph in phs.items():
    Uac, _ = M.full(ph); r = M.analyze(Uac, M.Zg, A, M.n, near_mm=3.0); c = np.array(r["idx"])
    ids = [M.lin(c + o) for o in M.STENCIL]
    Tp = jnp.asarray(M.T[:50] * 0)
    gl = -np.asarray(M.g_lam(jnp.asarray(ph, jnp.float32), jnp.asarray(M.T[ids]), jnp.asarray(M.dT[ids]), Tp))
    print(name, "lam64", lam64(ph, ids), "lam(grid f32)", r["lam_min"])
    for j in range(5):
        d = rng.standard_normal(512); d /= np.linalg.norm(d); eps = 1e-3
        fd = (lam64(ph + eps * d, ids) - lam64(ph - eps * d, ids)) / (2 * eps)
        print(" ad", round(float(gl @ d), 5), "fd64", round(fd, 5))
