"""Gor'kov ポテンシャル（design.md §2.2、specification.md §5.3）.

小粒子（a ≪ λ）近似:

    U = 2π a³ ρ₀ · [ f₁·⟨p²⟩ / (3 ρ₀² c₀²) − f₂·⟨v²⟩ / 2 ]

複素音圧の絶対値は RMS 規約（Phase 0 の校正と同一）のため、
⟨p²⟩ = |p|²、⟨v²⟩ = |∇p|² / (ρ₀ ω)²。∇p は伝播カーネルの JAX 自動微分で得る。
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np

from patlib.core.types import Precision, float_dtype
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.particle import Particle
from patlib.propagation.point_source import PointSourceModel

#: 1 チャンクあたりの観測点数（∇p の jacfwd は音圧の約 4 倍のメモリを使うため小さめ）
DEFAULT_CHUNK_SIZE = 16384


def single_frequency(array: TransducerArray) -> float:
    """アレイの単一周波数 [Hz]。混在は明示エラー（Gor'kov は単色場を仮定）."""
    freqs = np.unique(array.frequencies())
    if len(freqs) != 1:
        raise ValueError(
            f"Gor'kov 計算は全素子が同一周波数であることを前提とします。混在: {freqs} Hz"
        )
    return float(freqs[0])


def check_applicability(particle: Particle, medium: Medium, frequency: float) -> None:
    """小粒子近似の適用範囲を検査し、a > λ/10 なら警告して続行する."""
    wavelength = medium.sound_speed / frequency
    if particle.radius > wavelength / 10.0:
        warnings.warn(
            f"粒子半径 {particle.radius:.3g} m が λ/10 = {wavelength / 10.0:.3g} m を超えています。"
            "Gor'kov 小粒子近似の適用外のため結果は目安です",
            UserWarning,
            stacklevel=3,
        )


def pressure_and_gradient(
    array: TransducerArray,
    medium: Medium,
    points: np.ndarray,
    precision: Precision = "single",
    model: PointSourceModel | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """複素音圧 p (...,) と勾配 ∇p (..., 3) を返す（JAX 自動微分）."""
    model = model if model is not None else PointSourceModel()
    pts = np.asarray(points, dtype=float_dtype(precision))
    out_shape = pts.shape[:-1]
    flat = pts.reshape(-1, 3)

    fn = model.pressure_fn(array, medium, precision)
    grad_fn = jax.jit(jax.vmap(jax.jacfwd(lambda x: fn(x[None, :])[0])))

    p_chunks: list[np.ndarray] = []
    g_chunks: list[np.ndarray] = []
    for start in range(0, flat.shape[0], DEFAULT_CHUNK_SIZE):
        chunk = jnp.asarray(flat[start : start + DEFAULT_CHUNK_SIZE])
        p_chunks.append(np.asarray(fn(chunk)))
        g_chunks.append(np.asarray(grad_fn(chunk)))
    p = np.concatenate(p_chunks).reshape(out_shape)
    grad = np.concatenate(g_chunks).reshape(*out_shape, 3)
    return p, grad


def gorkov_from_field(
    p: np.ndarray,
    grad_p: np.ndarray,
    medium: Medium,
    particle: Particle,
    frequency: float,
) -> np.ndarray:
    """複素音圧と勾配から U [J] を合成する（RMS 規約）."""
    rho0 = medium.density
    c0 = medium.sound_speed
    omega = 2.0 * np.pi * frequency
    p_sq = np.abs(p) ** 2  # ⟨p²⟩（|p| は RMS）
    v_sq = np.sum(np.abs(grad_p) ** 2, axis=-1) / (rho0 * omega) ** 2  # ⟨v²⟩
    f1 = particle.f1(medium)
    f2 = particle.f2(medium)
    prefactor = 2.0 * np.pi * particle.radius**3 * rho0
    return prefactor * (f1 * p_sq / (3.0 * rho0**2 * c0**2) - f2 * v_sq / 2.0)


def gorkov_potential(
    array: TransducerArray,
    medium: Medium,
    particle: Particle,
    points: np.ndarray,
    precision: Precision = "single",
    model: PointSourceModel | None = None,
) -> np.ndarray:
    """観測点群 (..., 3) [m] の Gor'kov ポテンシャル (...) [J] を返す."""
    frequency = single_frequency(array)
    check_applicability(particle, medium, frequency)
    p, grad_p = pressure_and_gradient(array, medium, points, precision, model)
    return gorkov_from_field(p, grad_p, medium, particle, frequency)
