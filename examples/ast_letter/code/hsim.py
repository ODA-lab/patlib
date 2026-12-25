"""横置き対向アレイの音場・実効ポテンシャルを2D断面で計算し、npz に保存する."""
import sys, time, numpy as np
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.particle import Particle
from patlib.propagation.point_source import PointSourceModel
from patlib.physics.force import effective_potential, radiation_force
from patlib.physics.gorkov import gorkov_potential
from patlib.algorithms.registry import resolve

SEP = 0.24
medium = Medium(temperature=20.0, humidity=50.0)
particle = Particle(radius=0.0005, density=998.0)
model = PointSourceModel()

def vertical_array():
    return TransducerArray.opposed_pair(16, separation=SEP, name="v", directivity_model="ma40s4s")

def horizontal_array():
    v = vertical_array()
    ts = []
    for t in v.transducers:
        x, y, z = t.position; nx, ny, nz = t.normal
        ts.append(t.model_copy(update={"position": (z - SEP / 2, y, x + SEP / 2), "normal": (nz, ny, nx)}))
    return v.model_copy(update={"name": "h", "transducers": ts})

def drive(array, algo, target, **params):
    st = resolve(algo).solve(array, medium, [target], **params)
    return array.with_drive(st.phases_array())

def slice_xz(arr, xs, zs, y=0.0, want_force=False):
    X, Z = np.meshgrid(xs, zs)
    pts = np.stack([X, np.full_like(X, y), Z], -1).reshape(-1, 3)
    fn = model.pressure_fn(arr, medium, "single")
    import jax.numpy as jnp
    p = np.concatenate([np.asarray(fn(jnp.asarray(pts[i:i+65536], dtype=np.float32))) for i in range(0, len(pts), 65536)])
    spl = 20 * np.log10(np.maximum(np.abs(p), 1e-9) / 20e-6)
    ueff = effective_potential(arr, medium, particle, pts, "single", model)
    out = dict(X=X, Z=Z, spl=spl.reshape(X.shape), ueff=ueff.reshape(X.shape))
    if want_force:
        F = radiation_force(arr, medium, particle, pts, "single", model)
        out["fz"] = F[:, 2].reshape(X.shape) / (particle.mass * 9.80665)
        out["fx"] = F[:, 0].reshape(X.shape) / (particle.mass * 9.80665)
    return out

def slice_yz(arr, ys, zs, x=0.0):
    Y, Z = np.meshgrid(ys, zs)
    pts = np.stack([np.full_like(Y, x), Y, Z], -1).reshape(-1, 3)
    fn = model.pressure_fn(arr, medium, "single")
    import jax.numpy as jnp
    p = np.asarray(fn(jnp.asarray(pts, dtype=np.float32)))
    spl = 20 * np.log10(np.maximum(np.abs(p), 1e-9) / 20e-6)
    ueff = effective_potential(arr, medium, particle, pts, "single", model)
    return dict(Y=Y, Z=Z, spl=spl.reshape(Y.shape), ueff=ueff.reshape(Y.shape))

if __name__ == "__main__":
    t0 = time.time()
    tgt = (0.0, 0.0, SEP / 2)
    out = {}
    # 縦置き（既存構成）と横置き：全体 XZ 断面（y=0）、160 mm、256²
    xs = np.linspace(-0.08, 0.08, 256); zs = np.linspace(0.005, 0.165, 256)
    va = drive(vertical_array(), "twin", tgt)
    ha_f = drive(horizontal_array(), "focus", tgt)
    ha_t = drive(horizontal_array(), "twin", tgt, angle=np.pi / 2)
    out["v_full"] = slice_xz(va, xs, zs)
    out["hf_full"] = slice_xz(ha_f, xs, zs)
    out["ht_full"] = slice_xz(ha_t, xs, zs)
    print("full slices", time.time() - t0, flush=True)
    # 横置き：トラップ近傍 30 mm を低解像度 12² と高解像度 256² で（XZ と YZ）
    for name, arr in [("hf", ha_f), ("ht", ha_t)]:
        for res in (12, 256):
            xs2 = np.linspace(-0.015, 0.015, res); zs2 = np.linspace(SEP / 2 - 0.015, SEP / 2 + 0.015, res)
            out[f"{name}_xz_{res}"] = slice_xz(arr, xs2, zs2, want_force=(res == 256))
            out[f"{name}_yz_{res}"] = slice_yz(arr, xs2, zs2)
            print(name, res, time.time() - t0, flush=True)
    out["positions_h"] = ha_f.positions(); out["normals_h"] = ha_f.normals(); out["phases_hf"] = ha_f.phases(); out["phases_ht"] = ha_t.phases()
    out["positions_v"] = va.positions()
    np.savez("hsim_out.npz", **{f"{k}/{kk}": vv for k, v in out.items() if isinstance(v, dict) for kk, vv in v.items()},
             **{k: v for k, v in out.items() if not isinstance(v, dict)})
    print("done", time.time() - t0)
