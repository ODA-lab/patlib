"""3つの場の y-z 断面（極小点を通る）で、鞍点の高さより低く極小点につながる領域（井戸）と minimax 経路を出す."""
import json, heapq, numpy as np
import hopt512 as M
from scipy import ndimage
n = M.n; H = M.H
cap = dict(np.load("hopt_cap_phases.npz")); ms = dict(np.load("hopt_cap_ms_phases.npz"))
Cj = json.load(open("hopt_cap.json")); Mj = json.load(open("hopt_cap_ms.json"))
cases = [("f", "単焦点", M.base, 0.3, Cj["focus"]), ("l", "λ_min最適", ms["lam_sq_xy4"], Mj["lam_sq_xy4"]["a"], Mj["lam_sq_xy4"]),
         ("d", "ΔU最適", ms["dU_pert0"], Mj["dU_pert0"]["a"], Mj["dU_pert0"])]
def flood_path(U, start):
    best = np.full(U.shape, np.inf); par = {}; seen = np.zeros(U.shape, bool)
    pq = [(U[start], start)]; best[start] = U[start]
    nb = [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]
    while pq:
        lev, c = heapq.heappop(pq)
        if seen[c]: continue
        seen[c] = True
        if min(c) == 0 or max(c) == n - 1:
            path = [c]
            while path[-1] != start: path.append(par[path[-1]])
            return lev, path[::-1]
        for d in nb:
            q = (c[0]+d[0], c[1]+d[1], c[2]+d[2])
            if seen[q]: continue
            nl = max(lev, U[q])
            if nl < best[q]: best[q] = nl; par[q] = c; heapq.heappush(pq, (nl, q))
out = {"cells": [], "path": [], "pts": [], "meta": []}
for key, name, ph, a, info in cases:
    Uac, _ = M.full(ph); Ue = a * a * Uac + M.MG * M.Zg
    r = M.analyze(Uac, M.Zg, a, n, near_mm=3.0); c = tuple(r["idx"])
    lev, path = flood_path(Ue, c)
    # 鞍点 = 経路上で最大の点
    s = max(path, key=lambda q: Ue[q])
    basin = ndimage.label(Ue < lev)[0]; basin = basin == basin[c]
    i = c[0]
    rel = (Ue - Ue[c]) / M.MG * 1e3
    dUmm = (lev - Ue[c]) / M.MG * 1e3
    for j in range(n):
        for k in range(n):
            if basin[i, j, k]:
                out["cells"].append(dict(p=key, y=round((j - n // 2) * 0.5, 1), z=round((k - n // 2) * 0.5, 1), r=round(float(rel[i, j, k] / dUmm), 2)))
    # 経路（y-z に射影、出口まで）
    for q in path[::2] + [path[-1]]:
        out["path"].append(dict(p=key, y=(q[1] - n // 2) * 0.5, z=(q[2] - n // 2) * 0.5))
    out["pts"] += [dict(p=key, kind="min", y=(c[1]-n//2)*0.5, z=(c[2]-n//2)*0.5), dict(p=key, kind="saddle", y=(s[1]-n//2)*0.5, z=(s[2]-n//2)*0.5, x=(s[0]-n//2)*0.5)]
    out["meta"].append(dict(p=key, name=name, a=round(a, 2), lam=round(info["lam_min"], 2), dU=round(info["dU_mm"], 1), hold=round(info["hold_rate"] * 100, 1), xmin=(c[0]-n//2)*0.5))
    print(key, len([x for x in out["cells"] if x["p"] == key]), "cells", "dU", (lev - Ue[c]) / M.MG * 1e3, "saddle", s, "min", c)
json.dump(out, open("hbasin_fig.json", "w"), ensure_ascii=False, separators=(",", ":"))
print(len(json.dumps(out, ensure_ascii=False, separators=(",", ":"))))
