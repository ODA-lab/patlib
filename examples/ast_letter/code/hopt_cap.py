"""駆動振幅の上限と、領域外の音圧の上限を入れた最適化.
a = min(k·0.3, 0.3·PMAX / pmax_loc(φ))    （k = 単焦点に対する駆動振幅の上限倍率）
制約: a·pmax_out(φ) ≤ 0.3·PMAX  （±10 mm の外、アレイ面から 10 mm 以上離れた空間全体、2 mm 格子）
最終評価では領域外の最大音圧を細かい格子で確かめる。
"""
import json, sys, time
import numpy as np
import jax, jax.numpy as jnp
import hopt512 as M
import hopt_eq as EQ
from hgs_sweep_lib import gs_rand
from hpglobal import global_points, tmat, refine_max

A0 = M.A; PMAX = M.PMAX; n = M.n; H = M.H; MG = M.MG
t0 = time.time()
G = global_points(); Tg = tmat(G)
print("global grid", Tg.shape, f"{time.time()-t0:.0f}s", flush=True)
PREF = A0 * PMAX


def amp(ph, Tp, k):
    return jnp.minimum(k * A0, PREF / EQ.smax(jnp.abs(Tp @ jnp.exp(1j * ph))))


def gpen(ph, Tq, a):
    return 200.0 * jnp.sum(jnp.maximum(0.0, a * jnp.abs(Tq @ jnp.exp(1j * ph)) / PREF - 1.0) ** 2)


def f_dU(ph, Ts, dTs, Tp, Tq, dz, k):
    U, _ = M.uac_pts(ph, Ts, dTs); a = amp(ph, Tp, k)
    return -(a * a * (U[1] - U[0]) + MG * dz) / MG * 1e3 + gpen(ph, Tq, a)


def f_lam(ph, Ts, dTs, Tp, Tq, k):
    a = amp(ph, Tp, k)
    U, _ = M.uac_pts(ph, Ts, dTs); U = a * a * U; c = U[0]; kk = 1; d = {}
    for i in range(3):
        d[(i, 1)] = U[kk]; d[(i, -1)] = U[kk + 1]; kk += 2
    Hm = [[None] * 3 for _ in range(3)]
    for i in range(3):
        Hm[i][i] = (d[(i, 1)] + d[(i, -1)] - 2 * c) / H ** 2
    for i in range(3):
        for j in range(i + 1, 3):
            Hm[i][j] = Hm[j][i] = (U[kk] + U[kk + 3] - U[kk + 1] - U[kk + 2]) / (4 * H ** 2); kk += 4
    Hm = jnp.array([[Hm[i][j] for j in range(3)] for i in range(3)])
    return -jnp.linalg.eigvalsh(Hm)[0] / MG * 1e-3 + gpen(ph, Tq, a)

g_dU = jax.jit(jax.grad(f_dU)); g_lam = jax.jit(jax.grad(f_lam))


def state(ph, k):
    Uac, pabs = M.full(ph)
    a = min(k * A0, PREF / float(pabs.max()))
    pout = float(np.abs(Tg @ np.exp(1j * ph).astype(np.complex64)).max()) if True else 0
    return Uac, pabs, a, M.analyze(Uac, M.Zg, a, n, near_mm=3.0), pout


def optimize(kind, ph0, k, iters=300, lr=0.03, tag=""):
    ph = ph0.copy(); m = np.zeros_like(ph); v = np.zeros_like(ph); step = 0
    best = None; hist = []; ts = time.time()
    for it in range(iters):
        Uac, pabs, a, info, pout = state(ph, k)
        if info is None:
            ph = (best[1] if best else ph0).copy(); lr *= 0.5; m[:] = 0; v[:] = 0; step = 0; hist.append(None)
            if lr < 1e-4: break
            continue
        gr = a * pout / PREF
        score = info["dU_mm"] if kind == "dU" else info["lam_min"]
        if gr <= 1.0 + 1e-3 and (best is None or score > best[0]):
            best = (score, ph.copy(), dict(info, a=a, out_ratio=gr))
        hist.append(dict(dU=info["dU_mm"], lam=info["lam_min"], a=a, out=gr))
        c = np.array(info["idx"])
        Tp = jnp.asarray(M.T[np.argsort(pabs.ravel())[-50:]])
        e = np.exp(1j * ph).astype(np.complex64)
        Tq = jnp.asarray(Tg[np.argsort(np.abs(Tg @ e))[-50:]])
        php = jnp.asarray(ph, jnp.float32)
        if kind == "dU":
            s = c + np.round(np.array(info["escape_vec_mm"]) / (H * 1e3)).astype(int)
            ids = [M.lin(c), M.lin(s)]
            g = np.asarray(g_dU(php, jnp.asarray(M.T[ids]), jnp.asarray(M.dT[ids]), Tp, Tq, (s[2] - c[2]) * H, k))
        else:
            ids = [M.lin(c + o) for o in M.STENCIL]
            g = np.asarray(g_lam(php, jnp.asarray(M.T[ids]), jnp.asarray(M.dT[ids]), Tp, Tq, k))
        step += 1; m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        ph = ph - lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        if it % 100 == 0:
            print(kind, tag, it, round(info["dU_mm"], 2), round(info["lam_min"], 2), round(a, 3), round(gr, 2),
                  best and round(best[0], 3), f"{time.time()-ts:.0f}s", flush=True)
    return best, hist


def evaluate(ph, k):
    Uac, pabs, a, info, pout = state(ph, k)
    out = dict(a=a, k=k)
    if info is None: return out
    Ts = M.simulate(a * a * Uac + M.MG * M.Zg, info["idx"], M.dr0, M.v0)
    fine, where = refine_max(ph, G, Tg)
    out.update(info, hold_rate=float((Ts >= 1.0).mean()), hold=(Ts >= 1.0).tolist(),
               out_ratio_coarse=a * pout / PREF, out_ratio_fine=a * fine / PREF,
               out_where_mm=(np.asarray(where) * 1e3).tolist(), loc_ratio=a * float(pabs.max()) / PREF)
    return out


if __name__ == "__main__":
    ring = gs_rand([M.TGT + np.array((0, 4e-3 * np.cos(t), 4e-3 * np.sin(t))) for t in np.deg2rad(np.arange(0, 360, 60))])
    jobs = [("dU", 1.0, "focus"), ("dU", 1.5, "focus"), ("dU", 2.0, "focus"), ("dU", 3.0, "focus"), ("dU", 99.0, "focus"),
            ("lam", 3.0, "focus"), ("lam", 3.0, "ring")]
    inits = {"focus": M.base, "ring": ring}
    res = {}; phases = {"focus": M.base}
    res["focus"] = evaluate(M.base, 1.0)
    print("focus eval", {x: res["focus"][x] for x in ("out_ratio_coarse", "out_ratio_fine", "out_where_mm")}, flush=True)
    for kind, k, ini in jobs:
        name = f"{kind}_k{k}_{ini}"
        b, h = optimize(kind, inits[ini], k, tag=name)
        if b is None: print(name, "no feasible"); continue
        phases[name] = b[1]; r = evaluate(b[1], k); r["hist"] = h; res[name] = r
        print(name, {x: (round(r[x], 3) if isinstance(r.get(x), float) else r.get(x)) for x in
                     ("a", "lam_min", "dU_mm", "hold_rate", "loc_ratio", "out_ratio_coarse", "out_ratio_fine", "escape_vec_mm")},
              f"{time.time()-t0:.0f}s", flush=True)
        np.savez("hopt_cap_phases.npz", **phases)
        json.dump(res, open("hopt_cap.json", "w"))
    print("done", time.time() - t0)
