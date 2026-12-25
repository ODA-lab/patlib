"""外乱を与えた液滴の軌道計算で、保持率・保持時間を λ_min / ΔU と比べる.

運動方程式: m r'' = -∇U_eff(r) - c r'   （c = 6πμR, Stokes 抵抗）
U_eff は hshape.py と同じ伝達行列で 3D 格子（±10 mm, 0.5 mm）に計算し、
力は格子上の中心差分 → 三線形補間。反射・散乱・音響流・変形は含めない
（同じ近似モデル内での比較に限る）。

外乱: 各場の極小点を起点に、位置ずれ（等方ガウス σ_r）と初速度（等方ガウス σ_v）を K 通り。
全ての場で同じ乱数（共通乱数）を使う。境界から 1 mm 以内に入ったら「抜けた」。上限 T_max = 1 s。

対象:
  (A) λ_min = 1 /mm に揃えた場（hshape の a_eq）
  (B) a = 0.3 固定の場
"""
import json, sys, time
import numpy as np
from hshape import transfer, u_ac, analyze, modes, H, HALF, TGT, MG, G
from hsim import medium, particle, horizontal_array
from patlib.physics.focus import focus_phases

MU_AIR = 1.81e-5
C_DRAG = 6 * np.pi * MU_AIR * particle.radius
M = particle.mass


def regen_phases(arr, nsamp=300):
    """hshape.py と同じ乱数列で位相を再生成."""
    base = np.asarray(focus_phases(arr, medium, tuple(TGT)))
    B = modes(arr)
    rng = np.random.default_rng(0)
    out = []
    for s in range(nsamp):
        kind = "focus" if s == 0 else ("modes" if s % 3 else "noise")
        if kind == "focus":
            ph = base.copy()
        elif kind == "modes":
            amp = rng.uniform(0.2, 2.5); ph = base + B @ (rng.standard_normal(B.shape[1]) * amp / 2)
        else:
            amp = rng.uniform(0.2, 1.2); ph = base + rng.standard_normal(len(base)) * amp
        out.append(ph)
    return out


def trilinear(F, idxf):
    """F: (n,n,n,3), idxf: (K,3) 小数格子座標 → (K,3)."""
    n = F.shape[0]
    i0 = np.clip(np.floor(idxf).astype(int), 0, n - 2)
    t = idxf - i0
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * (t[:, 2] if dz else 1 - t[:, 2])
                out = out + w[:, None] * F[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
    return out


def simulate(Ue, start_idx, dr0, v0, tmax=1.0, dt=2e-4):
    """Ue: U_eff 格子 [J]. 戻り値: 各外乱の抜けるまでの時間（抜けなければ tmax）."""
    n = Ue.shape[0]
    gx, gy, gz = np.gradient(Ue, H)
    F = -np.stack([gx, gy, gz], -1)            # [N]
    r = (np.array(start_idx, float) * H)[None, :] + dr0   # 格子原点基準 [m]
    v = v0.copy()
    K = len(r); T = np.full(K, tmax); alive = np.ones(K, bool)
    lim_lo = 2 * H; lim_hi = (n - 3) * H              # 境界から 1 mm 以内で脱出
    a = trilinear(F, r / H) / M - C_DRAG / M * v
    steps = int(tmax / dt)
    for s in range(steps):
        # velocity Verlet（抵抗は半陰的に近似）
        v_half = v + 0.5 * dt * a
        r = r + dt * v_half
        out = ((r < lim_lo) | (r > lim_hi)).any(1) & alive
        T[out] = (s + 1) * dt; alive &= ~out
        if not alive.any():
            break
        rc = np.clip(r, 0, (n - 1) * H)
        a = trilinear(F, rc / H) / M - C_DRAG / M * v_half
        v = v_half + 0.5 * dt * a
    return T


if __name__ == "__main__":
    t0 = time.time()
    arr = horizontal_array()
    n = int(round(2 * HALF / H)) + 1
    ax = np.linspace(-HALF, HALF, n)
    X, Y, Zg = np.meshgrid(ax + TGT[0], ax + TGT[1], ax + TGT[2], indexing="ij")
    pts = np.stack([X, Y, Zg], -1).reshape(-1, 3)
    T, dT = transfer(arr, pts)
    print("transfer", f"{time.time()-t0:.0f}s", flush=True)
    phs = regen_phases(arr)
    res = json.load(open("hshape.json"))

    K = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    SR = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0e-3     # 位置ずれ σ [m]
    SV = float(sys.argv[3]) if len(sys.argv) > 3 else 0.10       # 速度 σ [m/s]
    rng = np.random.default_rng(42)
    dr0 = rng.standard_normal((K, 3)) * SR
    v0 = rng.standard_normal((K, 3)) * SV

    # 対象の選択: λ_min を揃えられた場から ΔU の分位で均等に 60 個 + 単焦点
    eq = [r for r in res if r["eq"] and abs(r["eq"]["lam_min"] - 1) < 0.1]
    eq = sorted(eq, key=lambda r: r["eq"]["dU_mm"])
    pick = sorted(set([0] + [eq[int(i)]["s"] for i in np.linspace(0, len(eq) - 1, 60)]))
    out = []
    for s in pick:
        r = res[s]
        Uac = u_ac(T, dT, phs[s])[0].reshape(n, n, n)
        row = dict(s=s, kind=r["kind"])
        for tag, a in (("eq", r["a_eq"]), ("fix", 0.3)):
            if a is None:
                continue
            info = analyze(Uac, Zg, a, n)
            if info is None:
                row[tag] = None; continue
            Ue = a * a * Uac + MG * Zg
            Ts = simulate(Ue, info["idx"], dr0, v0)
            info.update(a=float(a), hold_rate=float((Ts >= 1.0).mean()), hold_time=float(Ts.mean()))
            # エネルギー判定との一致: E0 < 鞍点 なら抜けない（はず）
            row[tag] = info
        out.append(row)
        e, f = row.get("eq"), row.get("fix")
        print(s, e and (round(e["lam_min"], 2), round(e["dU_mm"], 2), e["hold_rate"]),
              f and (round(f["lam_min"], 2), round(f["dU_mm"], 2), f["hold_rate"]), f"{time.time()-t0:.0f}s", flush=True)
    json.dump(dict(K=K, sigma_r=SR, sigma_v=SV, c_drag=C_DRAG, rows=out), open(sys.argv[4] if len(sys.argv) > 4 else "htraj.json", "w"), indent=1)
    print("done", time.time() - t0)
