"""音響放射力・実効ポテンシャル（design.md §2.3、specification.md §5.3）.

- F = −∇U（Gor'kov ポテンシャルの JAX 自動微分。音圧の二階微分まで自動で伝播）
- U_eff = U + m·g·z（gravity_enabled が偽のとき U_eff = U）
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from patlib.core.types import Precision, float_dtype
from patlib.core.units import GRAVITY_M_S2
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.particle import Particle
from patlib.physics import gorkov
from patlib.propagation.point_source import PointSourceModel

#: 1 チャンクあたりの観測点数（二階微分のためさらに小さめ）
DEFAULT_CHUNK_SIZE = 8192


def _u_single_builder(
    array: TransducerArray,
    medium: Medium,
    particle: Particle,
    precision: Precision,
    model: PointSourceModel,
):
    """1 観測点 (3,) → U [J] の微分可能な JAX 関数を構築する."""
    frequency = gorkov.single_frequency(array)
    omega = 2.0 * np.pi * frequency
    rho0 = medium.density
    c0 = medium.sound_speed
    f1 = particle.f1(medium)
    f2 = particle.f2(medium)
    prefactor = 2.0 * np.pi * particle.radius**3 * rho0
    fn = model.pressure_fn(array, medium, precision)

    def p_single(x: jnp.ndarray) -> jnp.ndarray:
        return fn(x[None, :])[0]

    def u_single(x: jnp.ndarray) -> jnp.ndarray:
        p = p_single(x)
        grad_p = jax.jacfwd(p_single)(x)  # (3,) 複素
        p_sq = jnp.abs(p) ** 2  # ⟨p²⟩（|p| は RMS 規約、design.md §2.2）
        v_sq = jnp.sum(jnp.abs(grad_p) ** 2) / (rho0 * omega) ** 2
        return prefactor * (f1 * p_sq / (3.0 * rho0**2 * c0**2) - f2 * v_sq / 2.0)

    return u_single


def radiation_force(
    array: TransducerArray,
    medium: Medium,
    particle: Particle,
    points: np.ndarray,
    precision: Precision = "single",
    model: PointSourceModel | None = None,
) -> np.ndarray:
    """観測点群 (..., 3) [m] の音響放射力 F = −∇U (..., 3) [N] を返す."""
    model = model if model is not None else PointSourceModel()
    frequency = gorkov.single_frequency(array)
    gorkov.check_applicability(particle, medium, frequency)

    pts = np.asarray(points, dtype=float_dtype(precision))
    out_shape = pts.shape[:-1]
    flat = pts.reshape(-1, 3)

    u_single = _u_single_builder(array, medium, particle, precision, model)
    force_fn = jax.jit(jax.vmap(lambda x: -jax.grad(u_single)(x)))

    chunks: list[np.ndarray] = []
    for start in range(0, flat.shape[0], DEFAULT_CHUNK_SIZE):
        chunk = jnp.asarray(flat[start : start + DEFAULT_CHUNK_SIZE])
        chunks.append(np.asarray(force_fn(chunk)))
    return np.concatenate(chunks).reshape(*out_shape, 3)


def effective_potential(
    array: TransducerArray,
    medium: Medium,
    particle: Particle,
    points: np.ndarray,
    precision: Precision = "single",
    model: PointSourceModel | None = None,
) -> np.ndarray:
    """実効ポテンシャル U_eff = U + m·g·z (...) [J] を返す."""
    pts = np.asarray(points, dtype=float_dtype(precision))
    u = gorkov.gorkov_potential(array, medium, particle, pts, precision, model)
    if not particle.gravity_enabled:
        return u
    return u + particle.mass * GRAVITY_M_S2 * pts[..., 2]
