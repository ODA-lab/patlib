"""位相ごとに、アレイ間の空間全体（粗い格子）での最大音圧を求める（a=1）."""
import numpy as np, jax, jax.numpy as jnp
from hshape import TGT
from hsim import medium, horizontal_array
from patlib.models import ma40s4s
from patlib.core import units
from patlib.propagation import directivity as directivity_mod
from patlib.propagation import point_source as ps

arr = horizontal_array()
model = directivity_mod.resolve("ma40s4s")
freqs = arr.frequencies()
ks = jnp.asarray(2 * np.pi * freqs / medium.sound_speed, dtype=jnp.float32)
alphas = jnp.asarray([medium.absorption_db_per_m(f) for f in freqs], dtype=jnp.float32)
strength = jnp.asarray(units.spl_to_pressure(ma40s4s.SPL_REF_DB) * ma40s4s.R_REF_M * np.ones(len(freqs)), dtype=jnp.float32)
P = jnp.asarray(arr.positions(), dtype=jnp.float32); Nn = jnp.asarray(arr.normals(), dtype=jnp.float32); R = jnp.asarray(arr.radii(), dtype=jnp.float32)

@jax.jit
def pabs(q, e):
    diff = q[:, None, :] - P[None]
    r_raw = jnp.sqrt(jnp.sum(diff * diff, -1)); r = jnp.maximum(r_raw, R)
    cos_t = jnp.clip(jnp.sum(diff * Nn, -1) / r_raw, -1.0, 1.0)
    theta = jnp.arccos(cos_t)
    gain = model.amplitude_gain(theta, ks * R)
    amp = strength / r * gain * 10.0 ** (-alphas * (r - ma40s4s.R_REF_M) / 20.0)
    return jnp.abs(jnp.sum(amp * jnp.exp(1j * ks * r) * e[None], -1))

def global_pmax(ph, h=0.002, margin=0.01):
    pos = np.asarray(arr.positions())
    xs = np.arange(pos[:, 0].min() + margin, pos[:, 0].max() - margin + 1e-9, h)
    ys = np.arange(pos[:, 1].min(), pos[:, 1].max() + 1e-9, h)
    zs = np.arange(pos[:, 2].min(), pos[:, 2].max() + 1e-9, h)
    G = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    e = jnp.asarray(np.exp(1j * ph).astype(np.complex64))
    best = (0, None)
    for i in range(0, len(G), 2048):
        v = np.asarray(pabs(jnp.asarray(G[i:i + 2048]), e))
        j = int(v.argmax())
        if v[j] > best[0]: best = (float(v[j]), G[i + j] - TGT)
    return best


@jax.jit
def _tmat(q):
    diff = q[:, None, :] - P[None]
    r_raw = jnp.sqrt(jnp.sum(diff * diff, -1)); r = jnp.maximum(r_raw, R)
    cos_t = jnp.clip(jnp.sum(diff * Nn, -1) / r_raw, -1.0, 1.0)
    gain = model.amplitude_gain(jnp.arccos(cos_t), ks * R)
    amp = strength / r * gain * 10.0 ** (-alphas * (r - ma40s4s.R_REF_M) / 20.0)
    return amp * jnp.exp(1j * ks * r)


def global_points(h=0.002, margin=0.01, exclude_half=0.010):
    pos = np.asarray(arr.positions())
    xs = np.arange(pos[:, 0].min() + margin, pos[:, 0].max() - margin + 1e-9, h)
    ys = np.arange(pos[:, 1].min(), pos[:, 1].max() + 1e-9, h)
    zs = np.arange(pos[:, 2].min(), pos[:, 2].max() + 1e-9, h)
    G = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)
    inside = (np.abs(G - TGT) <= exclude_half).all(1)
    return G[~inside].astype(np.float32)


def tmat(G, chunk=2048):
    out = np.empty((len(G), P.shape[0]), np.complex64)
    for i in range(0, len(G), chunk):
        out[i:i + chunk] = np.asarray(_tmat(jnp.asarray(G[i:i + chunk])))
    return out


def refine_max(ph, G, Tg, top=40, half=0.002, h=0.0004):
    """粗い格子の上位点のまわりを細かく調べて、領域外の最大音圧（a=1）を返す."""
    e = np.exp(1j * ph).astype(np.complex64)
    v = np.abs(Tg @ e); idx = np.argsort(v)[-top:]
    off = np.arange(-half, half + 1e-9, h)
    O = np.stack(np.meshgrid(off, off, off, indexing="ij"), -1).reshape(-1, 3)
    best = 0.0; where = None
    for i in idx:
        q = (G[i] + O).astype(np.float32)
        q = q[~(np.abs(q - TGT) <= 0.010).all(1)]
        pv = np.asarray(pabs(jnp.asarray(q), jnp.asarray(e)))
        j = int(pv.argmax())
        if pv[j] > best: best = float(pv[j]); where = q[j] - TGT
    return best, where
