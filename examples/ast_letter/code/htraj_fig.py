"""λ_min が同じ2つの場（76: ΔU 1.97 mm, 157: ΔU 4.68 mm）で、同じ外乱の軌道を記録する."""
import json, numpy as np
from hshape import transfer, u_ac, analyze, H, HALF, TGT, MG
from htraj import regen_phases, trilinear, M, C_DRAG
from hsim import horizontal_array
from scipy import ndimage
arr = horizontal_array(); n = int(round(2*HALF/H))+1; ax = np.linspace(-HALF, HALF, n)
X, Y, Zg = np.meshgrid(ax+TGT[0], ax+TGT[1], ax+TGT[2], indexing="ij")
T, dT = transfer(arr, np.stack([X, Y, Zg], -1).reshape(-1, 3))
phs = regen_phases(arr); res = json.load(open("hshape.json"))
rng = np.random.default_rng(42); K = 200
dr0 = rng.standard_normal((K, 3))*1e-3; v0 = rng.standard_normal((K, 3))*0.10
NT = 30
out = {}
for s in (134, 265):
    a = res[s]["a_eq"]; Uac = u_ac(T, dT, phs[s])[0].reshape(n, n, n); Ue = a*a*Uac + MG*Zg
    info = analyze(Uac, Zg, a, n); c = np.array(info["idx"])
    F = -np.stack(np.gradient(Ue, H), -1)
    r = (c*H)[None, :] + dr0[:NT]; v = v0[:NT].copy(); alive = np.ones(NT, bool); tout = np.full(NT, 1.0)
    dt = 2e-4; acc = trilinear(F, r/H)/M - C_DRAG/M*v; paths = [[] for _ in range(NT)]
    for st in range(5000):
        vh = v + 0.5*dt*acc; r = r + dt*vh
        out_ = ((r < 2*H) | (r > (n-3)*H)).any(1) & alive
        tout[out_] = (st+1)*dt; alive &= ~out_
        rc = np.clip(r, 0, (n-1)*H); acc = trilinear(F, rc/H)/M - C_DRAG/M*vh; v = vh + 0.5*dt*acc
        if st % 10 == 0:
            for k in range(NT):
                if alive[k] or out_[k]: paths[k].append(((rc[k]-c*H)*1e3).round(2).tolist())
    s_ = c + np.round(np.array(info["escape_vec_mm"])/0.5).astype(int)
    lev = Ue[tuple(s_)]; basin = ndimage.label(Ue < lev)[0]; basin = basin == basin[tuple(c)]
    rel = (Ue - Ue[tuple(c)])/(lev - Ue[tuple(c)])
    cells = [[(j-c[1])*0.5, (k-c[2])*0.5, float(rel[c[0], j, k])] for j in range(n) for k in range(n) if basin[c[0], j, k]]
    out[s] = dict(dU=info["dU_mm"], lam=info["lam_min"], a=a, saddle=((s_-c)*0.5).tolist(), hold_all=res[s].get("eq") and None,
                  escaped=(tout < 1.0).tolist(), paths=paths, cells=cells, n_out=int((tout < 1.0).sum()))
    print(s, info["dU_mm"], info["lam_min"], "escaped", int((tout < 1.0).sum()), "/", NT)
json.dump(out, open("htraj_fig.json", "w"))
