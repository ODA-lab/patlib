"""局所の硬さ λ_min を揃えたとき、脱出障壁 ΔU はどれだけばらつくか.

ChatGPT 指摘（λ_min と ΔU が一本の曲線に乗るなら ΔU を目的にする必要はない）への検証。
これまでの6条件は「同じ位相で振幅 a だけ変えた」ので、λ_min ∝ a² も ΔU も a の関数になり、
一本の曲線に乗るのは当然。ここでは「形の違う場」を多数作り、
  (1) 振幅 a を各場ごとに調整して λ_min を同じ値（既定 1 /mm）に揃え、そのときの ΔU を比べる
  (2) a = 0.3 固定での λ_min と ΔU の散布
を出す。

障壁の定義（改訂）：極小点から計算領域の境界までの経路のうち、経路上の最大値が最小となるもの
（minimax 経路、priority-flood）の最大値 − 極小値。最大値を与えたのが境界上の点なら
「鞍点ではなく領域の端で決まった（capped）」として区別する。鞍点で決まったものが物理的な障壁。

高速化：観測点 × 素子の伝達行列 T と勾配 ∂T/∂r を一度だけ計算し、位相ごとに行列積で U を出す。
"""
import json, time, heapq, sys
import numpy as np
import jax, jax.numpy as jnp
from patlib.models import ma40s4s
from patlib.core import units
from patlib.propagation import directivity as directivity_mod
from patlib.propagation import point_source as ps
from patlib.physics.focus import focus_phases
from hsim import SEP, medium, particle, horizontal_array

G = 9.80665
MG = particle.mass * G
H = 0.0005
HALF = 0.010
TGT = np.array([0.0, 0.0, SEP / 2])


def transfer(arr, pts, chunk=512):
    """T[m, N] = 素子 i を位相0・振幅1で駆動したときの点 m の複素音圧, dT[m, N, 3] = その空間勾配."""
    model = directivity_mod.resolve("ma40s4s")
    freqs = arr.frequencies()
    ks = jnp.asarray(2 * np.pi * freqs / medium.sound_speed, dtype=jnp.float32)
    alphas = jnp.asarray([medium.absorption_db_per_m(f) for f in freqs], dtype=jnp.float32)
    strength = jnp.asarray(units.spl_to_pressure(ma40s4s.SPL_REF_DB) * ma40s4s.R_REF_M * np.ones(len(freqs)), dtype=jnp.float32)
    P = jnp.asarray(arr.positions(), dtype=jnp.float32)
    Nn = jnp.asarray(arr.normals(), dtype=jnp.float32)
    R = jnp.asarray(arr.radii(), dtype=jnp.float32)

    def contrib(p3):  # (3,) -> (N,) complex
        diff = p3[None, :] - P
        r_raw = jnp.sqrt(jnp.sum(diff * diff, -1))
        r = jnp.maximum(r_raw, R)
        cos_t = jnp.clip(jnp.sum(diff * Nn, -1) / r_raw, -1.0, 1.0)
        near = jnp.abs(cos_t) >= 1.0 - ps._EPS_COS
        theta = jnp.where(near, jnp.where(cos_t > 0, 0.0, jnp.pi), jnp.arccos(jnp.where(near, 0.0, cos_t)))
        gain = model.amplitude_gain(theta, ks * R)
        absorption = 10.0 ** (-alphas * (r - ma40s4s.R_REF_M) / 20.0)
        amp = strength / r * gain * absorption
        return amp * jnp.exp(1j * ks * r)

    def re(p3): return jnp.real(contrib(p3))
    def im(p3): return jnp.imag(contrib(p3))
    f_t = jax.jit(jax.vmap(contrib))
    f_g = jax.jit(jax.vmap(lambda q: jax.jacfwd(re)(q) + 1j * jax.jacfwd(im)(q)))
    T = np.empty((len(pts), P.shape[0]), np.complex64)
    dT = np.empty((len(pts), P.shape[0], 3), np.complex64)
    for i in range(0, len(pts), chunk):
        q = jnp.asarray(pts[i:i + chunk], dtype=jnp.float32)
        T[i:i + chunk] = np.asarray(f_t(q))
        dT[i:i + chunk] = np.asarray(f_g(q))
    return T, dT


def u_ac(T, dT, phases):
    """a = 1 での Gor'kov ポテンシャル [J]（重力なし）."""
    e = np.exp(1j * phases).astype(np.complex64)
    p = T @ e
    g = np.einsum("mnk,n->mk", dT, e)
    rho0 = medium.density; c0 = medium.sound_speed; om = 2 * np.pi * 40000.0
    pref = 2 * np.pi * particle.radius ** 3 * rho0
    return pref * (particle.f1(medium) * np.abs(p) ** 2 / (3 * rho0 ** 2 * c0 ** 2)
                   - particle.f2(medium) * np.sum(np.abs(g) ** 2, -1) / (rho0 * om) ** 2 / 2), np.abs(p)


def hessian(U, idx, h):
    i, j, k = idx; Hm = np.zeros((3, 3)); e = np.eye(3, dtype=int); c = U[i, j, k]
    for a in range(3):
        p = tuple(np.array(idx) + e[a]); m = tuple(np.array(idx) - e[a])
        Hm[a, a] = (U[p] + U[m] - 2 * c) / h ** 2
        for b in range(a + 1, 3):
            pp = tuple(np.array(idx) + e[a] + e[b]); mm = tuple(np.array(idx) - e[a] - e[b])
            pm = tuple(np.array(idx) + e[a] - e[b]); mp = tuple(np.array(idx) - e[a] + e[b])
            Hm[a, b] = Hm[b, a] = (U[pp] + U[mm] - U[pm] - U[mp]) / (4 * h ** 2)
    return Hm


def flood(U, start):
    """minimax 経路で境界へ。戻り値 (障壁レベル, 決めた点, capped=境界点自身が最大値)."""
    n0, n1, n2 = U.shape
    best = np.full(U.shape, np.inf); best[start] = U[start]
    arg = {start: start}  # 経路上の最大値を与えた点
    pq = [(U[start], start, start)]
    nb = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    seen = np.zeros(U.shape, bool)
    while pq:
        lev, c, am = heapq.heappop(pq)
        if seen[c]: continue
        seen[c] = True
        i, j, k = c
        if i in (0, n0 - 1) or j in (0, n1 - 1) or k in (0, n2 - 1):
            return lev, am, am == c
        for d in nb:
            q = (i + d[0], j + d[1], k + d[2])
            if seen[q]: continue
            nl = max(lev, U[q]); na = q if U[q] >= lev else am
            if nl < best[q]:
                best[q] = nl; heapq.heappush(pq, (nl, q, na))
    return np.inf, None, True


def analyze(Uac, Z, a, n, near_mm=6.0):
    """振幅 a での目標近傍の極小（最も低いもの）について λ_min, ΔU, 脱出方向."""
    from scipy import ndimage
    Ue = a * a * Uac + MG * Z
    mn = ndimage.minimum_filter(Ue, size=3, mode="nearest")
    cand = np.argwhere(Ue == mn)
    c0 = np.array([n // 2] * 3)
    cand = [tuple(c) for c in cand if (c > 0).all() and (c < n - 1).all()
            and np.linalg.norm((c - c0) * H * 1e3) <= near_mm]
    if not cand:
        return None
    c = min(cand, key=lambda t: Ue[t])
    ev = np.linalg.eigvalsh(hessian(Ue, c, H)) / MG * 1e-3
    lev, sad, capped = flood(Ue, c)
    d = (np.array(sad) - np.array(c)) * H * 1e3
    return dict(idx=[int(v) for v in c], pos_mm=[float(v) for v in (np.array(c) - c0) * H * 1e3],
                lam_min=float(ev[0]), dU_mm=float((lev - Ue[c]) / MG * 1e3), capped=bool(capped),
                escape_vec_mm=[float(v) for v in d])


def modes(arr):
    """各アレイ面ごとの低次の位相モード（面内座標 u, v を [-1,1] に正規化）."""
    pos = arr.positions(); nrm = arr.normals()
    face = (nrm[:, 0] > 0).astype(int)  # 2 面
    u = pos[:, 1] / np.abs(pos[:, 1]).max(); v = (pos[:, 2] - TGT[2]) / np.abs(pos[:, 2] - TGT[2]).max()
    basis = []
    for f in (0, 1):
        m = (face == f).astype(float)
        for b in (u, v, u * u, v * v, u * v, np.ones_like(u)):
            basis.append(m * b)
    return np.stack(basis, 1)  # (N, 12)


if __name__ == "__main__":
    t0 = time.time()
    arr = horizontal_array()
    n = int(round(2 * HALF / H)) + 1
    ax = np.linspace(-HALF, HALF, n)
    X, Y, Zg = np.meshgrid(ax + TGT[0], ax + TGT[1], ax + TGT[2], indexing="ij")
    pts = np.stack([X, Y, Zg], -1).reshape(-1, 3)
    T, dT = transfer(arr, pts)
    print("transfer", T.shape, f"{time.time()-t0:.0f}s", flush=True)
    Z = Zg

    base = np.asarray(focus_phases(arr, medium, tuple(TGT)))
    B = modes(arr)
    rng = np.random.default_rng(0)
    nsamp = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    LAM = 1.0
    out = []
    for s in range(nsamp):
        kind = "focus" if s == 0 else ("modes" if s % 3 else "noise")
        if kind == "focus":
            ph = base.copy(); amp = 0.0
        elif kind == "modes":
            amp = rng.uniform(0.2, 2.5)
            ph = base + B @ (rng.standard_normal(B.shape[1]) * amp / 2)
        else:
            amp = rng.uniform(0.2, 1.2)
            ph = base + rng.standard_normal(len(base)) * amp
        U1, pabs = u_ac(T, dT, ph)
        Uac = U1.reshape(n, n, n)
        # (1) λ_min を LAM に揃える
        a = 0.3; r1 = None
        for _ in range(8):
            r1 = analyze(Uac, Z, a, n)
            if r1 is None or r1["lam_min"] <= 0: break
            a = a * np.sqrt(LAM / r1["lam_min"])
            if a > 3: break
        r1 = analyze(Uac, Z, a, n) if a <= 3 else None
        # (2) a = 0.3 固定
        r2 = analyze(Uac, Z, 0.3, n)
        pmax_at = float(pabs.reshape(n, n, n)[tuple(r1["idx"])]) if r1 else None
        out.append(dict(s=s, kind=kind, amp=float(amp), a_eq=float(a) if r1 else None, eq=r1, fix=r2,
                        p_at_min_a1=pmax_at, p_max_a1=float(pabs.max())))
        if s % 10 == 0:
            print(s, kind, f"{amp:.2f}", r1 and (round(a, 3), round(r1['lam_min'], 2), round(r1['dU_mm'], 2), r1['capped']),
                  r2 and (round(r2['lam_min'], 2), round(r2['dU_mm'], 2)), f"{time.time()-t0:.0f}s", flush=True)
    json.dump(out, open("hshape.json", "w"), indent=1)
    print("done", time.time() - t0)
