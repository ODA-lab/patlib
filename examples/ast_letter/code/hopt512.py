"""素子ごとの位相（512次元）での最適化と、既存手法風のベースラインの比較.

- ΔU最適(512): 鞍点と極小点を離散探索（priority-flood）で毎回求め、その2点での U の差を
  位相で微分して上る（包絡線定理：鞍点・極小点が一意なら、点を固定した微分が ΔU の勾配）。
- λ_min最適(512): 極小点まわり19点の差分ヘッセ行列の最小固有値を位相で微分。
- 制約: 計算領域内の最大音圧 ≤ 単焦点（上位50点にペナルティ）、極小が目標から3 mm以内
  （外れたら一歩戻して学習率を半分）。振幅 a = 0.3 固定。
- ベースライン: 単焦点（= 1点の GS-PAT）、複数焦点を GS で作る「広い罠」（DS-PAT風）。
- 評価は「同じ最大音圧」にそろえる：各位相で a を、最大音圧が単焦点 a=0.3 と同じになるよう決める。
  そのうえで λ_min, ΔU, 保持率（外乱1000通り、最適化に不使用）, ΔU/mg = 3 mm に必要な最大音圧。
"""
import json, sys, time
import numpy as np
import jax, jax.numpy as jnp
from hshape import transfer, u_ac, analyze, H, HALF, TGT, MG
from htraj import simulate
from hsim import medium, particle, horizontal_array
from patlib.physics.focus import focus_phases

jax.config.update("jax_enable_x64", False)
A = 0.3
ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 250
t0 = time.time()

arr = horizontal_array()
n = int(round(2 * HALF / H)) + 1
ax = np.linspace(-HALF, HALF, n)
X, Y, Zg = np.meshgrid(ax + TGT[0], ax + TGT[1], ax + TGT[2], indexing="ij")
pts = np.stack([X, Y, Zg], -1).reshape(-1, 3)
T, dT = transfer(arr, pts)
base = np.asarray(focus_phases(arr, medium, tuple(TGT)))
print("transfer", f"{time.time()-t0:.0f}s", flush=True)

rho0 = medium.density; c0 = medium.sound_speed; om = 2 * np.pi * 40000.0
pref = 2 * np.pi * particle.radius ** 3 * rho0
C1 = float(pref * particle.f1(medium) / (3 * rho0 ** 2 * c0 ** 2))
C2 = float(pref * particle.f2(medium) / (rho0 * om) ** 2 / 2)


def full(ph):
    U1, pabs = u_ac(T, dT, ph)
    return U1.reshape(n, n, n), pabs.reshape(n, n, n)


U0, p0 = full(base)
PMAX = float(p0.max())
lin = lambda idx: int(np.ravel_multi_index(tuple(idx), (n, n, n)))


def uac_pts(ph, Ts, dTs):
    e = jnp.exp(1j * ph)
    p = Ts @ e
    g = jnp.einsum("mnk,n->mk", dTs, e)
    return C1 * jnp.abs(p) ** 2 - C2 * jnp.sum(jnp.abs(g) ** 2, -1), jnp.abs(p)


def pen_fn(pabs):
    return 200.0 * jnp.sum(jnp.maximum(0.0, pabs / PMAX - 1.0) ** 2)


@jax.jit
def loss_dU(ph, Ts, dTs, Tp):
    U, _ = uac_pts(ph, Ts, dTs)            # Ts: [min, saddle]
    _, pp = uac_pts(ph, Tp, jnp.zeros((Tp.shape[0], Tp.shape[1], 3), Tp.dtype))
    dU = A * A * (U[1] - U[0]) / MG * 1e3   # 重力の差は定数
    return -dU + pen_fn(pp)


E = np.eye(3, dtype=int)
STENCIL = [np.zeros(3, int)] + [s * E[a] for a in range(3) for s in (1, -1)] + \
          [s1 * E[a] + s2 * E[b] for a in range(3) for b in range(a + 1, 3) for s1 in (1, -1) for s2 in (1, -1)]


@jax.jit
def loss_lam(ph, Ts, dTs, Tp):
    U, _ = uac_pts(ph, Ts, dTs)
    U = A * A * U
    c = U[0]
    Hm = [[None] * 3 for _ in range(3)]
    k = 1
    d = {}
    for a in range(3):
        d[(a, 1)] = U[k]; d[(a, -1)] = U[k + 1]; k += 2
    for a in range(3):
        Hm[a][a] = (d[(a, 1)] + d[(a, -1)] - 2 * c) / H ** 2
    for a in range(3):
        for b in range(a + 1, 3):
            pp_, pm_, mp_, mm_ = U[k], U[k + 1], U[k + 2], U[k + 3]; k += 4
            Hm[a][b] = Hm[b][a] = (pp_ + mm_ - pm_ - mp_) / (4 * H ** 2)
    Hm = jnp.array([[Hm[i][j] for j in range(3)] for i in range(3)])
    lam = jnp.linalg.eigvalsh(Hm)[0] / MG * 1e-3
    _, pp = uac_pts(ph, Tp, jnp.zeros((Tp.shape[0], Tp.shape[1], 3), Tp.dtype))
    return -lam + pen_fn(pp)


g_dU = jax.jit(jax.grad(loss_dU))
g_lam = jax.jit(jax.grad(loss_lam))


def optimize(kind, ph0, iters=ITERS, lr=0.03, tag=""):
    ph = ph0.copy(); m = np.zeros_like(ph); v = np.zeros_like(ph)
    best = None; hist = []; prev = ph.copy(); step = 0
    for it in range(iters):
        Uac, pabs = full(ph)
        info = analyze(Uac, Zg, A, n, near_mm=3.0)
        if info is None:
            # 極小が目標から外れた: 最良点へ戻し、学習率を下げてモーメントをリセット
            ph = (best[1] if best else prev).copy(); lr *= 0.5; hist.append(None)
            m[:] = 0; v[:] = 0; step = 0
            if lr < 1e-4:
                break
            continue
        pr = float(pabs.max() / PMAX)
        score = info["dU_mm"] if kind == "dU" else info["lam_min"]
        if pr <= 1.0 + 1e-3 and (best is None or score > best[0]):
            best = (score, ph.copy(), dict(info, pmax_ratio=pr))
        hist.append(dict(dU=info["dU_mm"], lam=info["lam_min"], pr=pr))
        c = np.array(info["idx"])
        top = np.argsort(pabs.ravel())[-50:]
        Tp = jnp.asarray(T[top])
        if kind == "dU":
            s = c + np.round(np.array(info["escape_vec_mm"]) / (H * 1e3)).astype(int)
            ids = [lin(c), lin(s)]
            g = np.asarray(g_dU(jnp.asarray(ph, jnp.float32), jnp.asarray(T[ids]), jnp.asarray(dT[ids]), Tp))
        else:
            ids = [lin(c + o) for o in STENCIL]
            g = np.asarray(g_lam(jnp.asarray(ph, jnp.float32), jnp.asarray(T[ids]), jnp.asarray(dT[ids]), Tp))
        step += 1
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        prev = ph.copy()
        ph = ph - lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        if it % 25 == 0:
            print(kind, tag, it, round(info["dU_mm"], 3), round(info["lam_min"], 3), round(pr, 3),
                  best and round(best[0], 3), f"{time.time()-t0:.0f}s", flush=True)
    return best, hist


def gs(points, iters=200):
    """複数焦点の GS（等振幅）."""
    Tf, _ = transfer(arr, np.asarray(points))
    e = np.exp(1j * base)
    for _ in range(iters):
        p = Tf @ e
        q = np.exp(1j * np.angle(p))
        e = np.exp(1j * np.angle(Tf.conj().T @ q))
    return np.angle(e)


rng_d = np.random.default_rng(7); K = 1000
dr0 = rng_d.standard_normal((K, 3)) * 1e-3
v0 = rng_d.standard_normal((K, 3)) * 0.10


def evaluate(ph):
    Uac, pabs = full(ph)
    pm = float(pabs.max())
    a_eq = A * PMAX / pm
    info = analyze(Uac, Zg, a_eq, n, near_mm=3.0)
    out = dict(pmax_ratio_a1=pm / PMAX, a_eq=a_eq)
    if info is None:
        return out
    Ts = simulate(a_eq * a_eq * Uac + MG * Zg, info["idx"], dr0, v0)
    out.update(info, hold_rate=float((Ts >= 1.0).mean()), hold=(Ts >= 1.0).tolist())
    # ΔU/mg = 3 mm に必要な振幅 → 最大音圧（単焦点 a=1 の最大音圧比）
    lo, hi = 0.05, 1.5
    def dU_at(a):
        r = analyze(Uac, Zg, a, n, near_mm=3.0)
        return -1 if r is None else r["dU_mm"]
    if dU_at(hi) < 3:
        out["P3"] = None
    else:
        for _ in range(25):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if dU_at(mid) < 3 else (lo, mid)
        out["P3"] = hi * pm / PMAX
    return out


if __name__ == "__main__":
    phases = {"focus": base}
    d = 0.003
    for name, offs in (("gs_y3", [(0, d, 0), (0, -d, 0)]), ("gs_z3", [(0, 0, d), (0, 0, -d)]),
                       ("gs_sq3", [(0, d, d), (0, -d, d), (0, d, -d), (0, -d, -d)]),
                       ("gs_y5", [(0, .005, 0), (0, -.005, 0)]), ("gs_z5", [(0, 0, .005), (0, 0, -.005)])):
        phases[name] = gs([TGT + np.array(o) for o in offs])
    prev20 = json.load(open("hopt_a0.3.json"))
    from hopt import poly_modes
    B = poly_modes(arr)
    for k in ("lam_opt", "dU_opt"):
        phases[k + "20"] = base + B @ np.asarray(prev20["results"][k]["c"])

    runs = {}
    for kind in ("dU", "lam"):
        best, hist = optimize(kind, base)
        phases[f"{kind}_opt512"] = best[1]
        runs[kind] = dict(best_info=best[2], hist=hist)
        print(kind, "best", best[2], f"{time.time()-t0:.0f}s", flush=True)

    res = {}
    for name, ph in phases.items():
        r = evaluate(ph)
        res[name] = r
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                     if k in ("a_eq", "lam_min", "dU_mm", "hold_rate", "P3", "pos_mm")}, f"{time.time()-t0:.0f}s", flush=True)
    np.savez("hopt512_phases.npz", **{k: np.asarray(v) for k, v in phases.items()})
    json.dump(dict(A=A, PMAX=PMAX, iters=ITERS, runs=runs, eval=res), open("hopt512.json", "w"))
    print("done", time.time() - t0)
