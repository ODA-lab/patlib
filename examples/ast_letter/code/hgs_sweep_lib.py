"""GS 複数焦点の配置を変えたときの λ_min / ΔU / 保持率（同じ最大音圧）. GS4 が特異例でないかの確認."""
import json, numpy as np
import hopt512 as M

def gs_rand(points, seeds=5, iters=300):
    Tf, _ = M.transfer(M.arr, np.asarray(points)); out = None
    for s in range(seeds):
        e = np.exp(1j * np.random.default_rng(100 + s).uniform(0, 2 * np.pi, 512))
        for _ in range(iters):
            q = np.exp(1j * np.angle(Tf @ e)); e = np.exp(1j * np.angle(Tf.conj().T @ q))
        sc = np.abs(Tf @ e).min()
        if out is None or sc > out[0]: out = (sc, np.angle(e))
    return out[1]

