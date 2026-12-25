"""同じ最大音圧（領域内）での最適化：振幅 a を位相ごとに a = 0.3·PMAX/pmax(φ) と決め、その a での ΔU / λ_min を最大化.
hopt512 の定式化（a=0.3 固定・pmax≤PMAX）は、音圧を広く分散させて大きな a で駆動する解を不当に不利にしていた。
"""
import json, sys, time
import numpy as np
import jax, jax.numpy as jnp
import hopt512 as M
from hgs_sweep_lib import gs_rand

A0 = M.A; PMAX = M.PMAX; n = M.n; H = M.H; MG = M.MG; Q = 40.0


def smax(pp):  # 上位点の p-ノルム（滑らかな最大）
    r = pp / PMAX
    return PMAX * jnp.sum(r ** Q) ** (1 / Q)


def amp_of(ph, Tp):
    pp = jnp.abs(Tp @ jnp.exp(1j * ph))
    return A0 * PMAX / smax(pp)


@jax.jit
def f_dU(ph, Ts, dTs, Tp, dz):
    U, _ = M.uac_pts(ph, Ts, dTs)
    a = amp_of(ph, Tp)
    return -(a * a * (U[1] - U[0]) + MG * dz) / MG * 1e3


@jax.jit
def f_lam(ph, Ts, dTs, Tp):
    U, _ = M.uac_pts(ph, Ts, dTs)
    a = amp_of(ph, Tp)
    U = a * a * U; c = U[0]; k = 1; d = {}
    for i in range(3):
        d[(i, 1)] = U[k]; d[(i, -1)] = U[k + 1]; k += 2
    Hm = [[None] * 3 for _ in range(3)]
    for i in range(3):
        Hm[i][i] = (d[(i, 1)] + d[(i, -1)] - 2 * c) / H ** 2
    for i in range(3):
        for j in range(i + 1, 3):
            Hm[i][j] = Hm[j][i] = (U[k] + U[k + 3] - U[k + 1] - U[k + 2]) / (4 * H ** 2); k += 4
    Hm = jnp.array([[Hm[i][j] for j in range(3)] for i in range(3)])
    return -jnp.linalg.eigvalsh(Hm)[0] / MG * 1e-3

g_dU = jax.jit(jax.grad(f_dU)); g_lam = jax.jit(jax.grad(f_lam))


def state(ph):
    Uac, pabs = M.full(ph)
    a = A0 * PMAX / float(pabs.max())
    return Uac, pabs, a, M.analyze(Uac, M.Zg, a, n, near_mm=3.0)


def optimize(kind, ph0, iters=300, lr=0.03, tag=""):
    ph = ph0.copy(); m = np.zeros_like(ph); v = np.zeros_like(ph); step = 0
    best = None; hist = []; t0 = time.time()
    for it in range(iters):
        Uac, pabs, a, info = state(ph)
        if info is None:
            ph = (best[1] if best else ph0).copy(); lr *= 0.5; m[:] = 0; v[:] = 0; step = 0; hist.append(None)
            if lr < 1e-4: break
            continue
        score = info["dU_mm"] if kind == "dU" else info["lam_min"]
        if best is None or score > best[0]:
            best = (score, ph.copy(), dict(info, a=a))
        hist.append(dict(dU=info["dU_mm"], lam=info["lam_min"], a=a))
        c = np.array(info["idx"]); top = np.argsort(pabs.ravel())[-50:]; Tp = jnp.asarray(M.T[top])
        php = jnp.asarray(ph, jnp.float32)
        if kind == "dU":
            s = c + np.round(np.array(info["escape_vec_mm"]) / (H * 1e3)).astype(int)
            ids = [M.lin(c), M.lin(s)]; dz = (s[2] - c[2]) * H
            g = np.asarray(g_dU(php, jnp.asarray(M.T[ids]), jnp.asarray(M.dT[ids]), Tp, dz))
        else:
            ids = [M.lin(c + o) for o in M.STENCIL]
            g = np.asarray(g_lam(php, jnp.asarray(M.T[ids]), jnp.asarray(M.dT[ids]), Tp))
        step += 1; m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        ph = ph - lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        if it % 50 == 0:
            print(kind, tag, it, round(info["dU_mm"], 3), round(info["lam_min"], 3), round(a, 3), round(best[0], 3), f"{time.time()-t0:.0f}s", flush=True)
    return best, hist


if __name__ == "__main__":
    T0 = M.TGT
    inits = {"focus": M.base}
    for d in (3.0, 4.0, 5.0):
        inits[f"gs_sqxy{d}"] = gs_rand([T0 + np.array((s1 * d * 1e-3, s2 * d * 1e-3, 0)) for s1 in (1, -1) for s2 in (1, -1)])
    inits["gs_ring6_4"] = gs_rand([T0 + np.array((0, 4e-3 * np.cos(t), 4e-3 * np.sin(t))) for t in np.deg2rad(np.arange(0, 360, 60))])
    for k, ph in inits.items():
        _, _, a, info = state(ph)
        print("init", k, round(a, 3), info and (round(info["dU_mm"], 2), round(info["lam_min"], 2)), flush=True)
    phases = {}; runs = {}
    for k in ("focus", "gs_sqxy3.0", "gs_sqxy4.0", "gs_sqxy5.0"):
        b, h = optimize("dU", inits[k], tag=k)
        if b: phases["dUeq_" + k] = b[1]; runs["dUeq_" + k] = dict(best_info=b[2], hist=h); print("best dU", k, round(b[0], 3), flush=True)
    for k in ("focus", "gs_sqxy4.0", "gs_ring6_4"):
        b, h = optimize("lam", inits[k], tag=k)
        if b: phases["lameq_" + k] = b[1]; runs["lameq_" + k] = dict(best_info=b[2], hist=h); print("best lam", k, round(b[0], 3), flush=True)
    res = {}
    for k, ph in phases.items():
        r = M.evaluate(ph); res[k] = r
        print(k, {x: (round(v, 3) if isinstance(v, float) else v) for x, v in r.items() if x in ("a_eq", "lam_min", "dU_mm", "hold_rate", "P3", "pos_mm")}, flush=True)
    np.savez("hopt_eq_phases.npz", **phases)
    json.dump(dict(runs=runs, eval=res), open("hopt_eq.json", "w"))
    print("done")
