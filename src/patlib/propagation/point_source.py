"""点音源モデル M1（design.md §2、specification.md §5.2）.

MA40S4S 校正（120 dB SPL @ 30 cm, 10 Vrms）に基づく絶対音圧 [Pa] を、
指向性・空気吸収・複素フェーザ和込みで計算する JAX 実装。

- 距離減衰: 振幅 1/r 則
- 指向性: 素子ごとの directivity_model 名で解決（省略時 MA40S4S テーブル）
- 空気吸収: 10^(−α·(r−r_ref)/20) の係数（媒質で ON/OFF）
- r=0 特異点: 素子半径を最小距離としてクランプ
- メモリ: 観測点をチャンク分割して計算（素子数×観測点の中間配列を制限）
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from patlib.core import units
from patlib.core.types import Precision, complex_dtype, float_dtype
from patlib.models import ma40s4s
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.propagation import directivity as directivity_mod

#: 1 チャンクあたりの観測点数の既定値（素子 256 個 × 65536 点 ≈ 数百 MB に収まる）
DEFAULT_CHUNK_SIZE = 65536

_EPS_R = 1e-12
#: 軸近傍判定 |cos θ| ≥ 1 − _EPS_COS（θ ≲ 0.08°）。軸上の二階微分 NaN 対策（2026-08-22）
_EPS_COS = 1e-6


class PointSourceModel:
    """点音源伝播モデル（PropagationModel 実装）."""

    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE) -> None:
        self._chunk_size = chunk_size
        self._kernel_cache: dict[tuple, object] = {}

    def compute_pressure(
        self,
        array: TransducerArray,
        medium: Medium,
        points: np.ndarray,
        precision: Precision = "single",
    ) -> np.ndarray:
        """観測点群 (..., 3) [m] の複素音圧 (...) [Pa] を返す（NumPy 配列）."""
        pts = np.asarray(points, dtype=float_dtype(precision))
        out_shape = pts.shape[:-1]
        flat = pts.reshape(-1, 3)

        inputs = self._prepare_inputs(array, medium, precision)
        kernel = self._get_kernel(array, precision)

        chunks: list[np.ndarray] = []
        for start in range(0, flat.shape[0], self._chunk_size):
            chunk = jnp.asarray(flat[start : start + self._chunk_size])
            chunks.append(np.asarray(kernel(chunk, *inputs)))
        field = np.concatenate(chunks) if chunks else np.zeros(0, complex_dtype(precision))
        return field.reshape(out_shape)

    def compute_pressure_device(
        self,
        array: TransducerArray,
        medium: Medium,
        flat_points: np.ndarray,
        precision: Precision = "single",
    ) -> jax.Array:
        """フラットな観測点 (m, 3) の複素音圧を JAX デバイス配列のまま返す.

        engine 層が solve 時間と JAX→NumPy 転送時間を分離計測するための API。
        チャンク分割は呼び出し側の責務。
        """
        inputs = self._prepare_inputs(array, medium, precision)
        kernel = self._get_kernel(array, precision)
        pts = jnp.asarray(np.asarray(flat_points, dtype=float_dtype(precision)))
        return kernel(pts, *inputs)

    def pressure_fn(self, array: TransducerArray, medium: Medium, precision: Precision = "single"):
        """観測点 (m, 3) の JAX 配列 → 複素音圧 (m,) の微分可能関数を返す.

        physics 層（Gor'kov・力）が JAX 自動微分で ∇p を得るための境界。
        返される関数は jit / vmap / jacfwd 可能。
        """
        inputs = self._prepare_inputs(array, medium, precision)
        kernel = self._get_kernel(array, precision)
        return lambda pts: kernel(pts, *inputs)

    # ---- 内部 ----

    def _prepare_inputs(
        self, array: TransducerArray, medium: Medium, precision: Precision
    ) -> tuple:
        fdtype = float_dtype(precision)
        freqs = array.frequencies()
        # 素子ごとの波数と空気吸収係数（周波数の種類ごとに一度だけ算出）
        alpha_by_f = {f: medium.absorption_db_per_m(f) for f in np.unique(freqs)}
        alphas = np.array([alpha_by_f[f] for f in freqs])
        ks = 2.0 * np.pi * freqs / medium.sound_speed
        # 校正済みソース強度 [Pa·m]: a_i × (基準 SPL の音圧) × 基準距離
        strength = (
            array.amplitudes()
            * array.enabled_mask()
            * units.spl_to_pressure(ma40s4s.SPL_REF_DB)
            * ma40s4s.R_REF_M
        )
        to = lambda a: jnp.asarray(np.asarray(a, dtype=fdtype))  # noqa: E731
        return (
            to(array.positions()),
            to(array.normals()),
            to(strength),
            to(array.phases()),
            to(ks),
            to(alphas),
            to(array.radii()),
        )

    def _get_kernel(self, array: TransducerArray, precision: Precision):
        names = tuple(t.directivity_model for t in array.transducers)
        key = (precision, names)
        if key not in self._kernel_cache:
            groups = []
            for name in dict.fromkeys(names):  # 挿入順を保った一意化
                model = directivity_mod.resolve(name)
                idx = jnp.asarray([i for i, n in enumerate(names) if n == name], dtype=jnp.int32)
                groups.append((idx, model))
            self._kernel_cache[key] = _build_kernel(groups, complex_dtype(precision))
        return self._kernel_cache[key]


def _build_kernel(groups: list, cdtype: type):
    """観測点チャンク (m, 3) → 複素音圧 (m,) の JIT カーネルを構築する."""

    def kernel(pts, positions, normals, strength, phases, ks, alphas, radii):
        diff = pts[:, None, :] - positions[None, :, :]  # (m, N, 3)
        r_raw = jnp.sqrt(jnp.sum(diff * diff, axis=-1))  # (m, N)
        r = jnp.maximum(r_raw, radii[None, :])  # r=0 クランプ（素子半径）
        safe_r = jnp.where(r_raw > _EPS_R, r_raw, 1.0)
        cos_theta = jnp.sum(diff * normals[None, :, :], axis=-1) / safe_r
        cos_theta = jnp.where(r_raw > _EPS_R, cos_theta, 1.0)  # 素子上は軸上扱い
        # |cos θ| = 1（素子軸上）では arccos の微分が発散し、力（二階自動微分）が NaN になる。
        # 二重 where: 軸近傍（|cos θ| ≥ 1 − _EPS_COS）は θ を厳密に 0 / π とし（校正値を保つ）、
        # arccos には安全な入力だけを渡して微分を有限化する（軸上の指向性勾配は対称性から 0）
        cos_theta = jnp.clip(cos_theta, -1.0, 1.0)
        near_axis = jnp.abs(cos_theta) >= 1.0 - _EPS_COS
        safe_cos = jnp.where(near_axis, 0.0, cos_theta)
        theta = jnp.where(near_axis, jnp.where(cos_theta > 0.0, 0.0, jnp.pi), jnp.arccos(safe_cos))

        ka = ks * radii  # 素子ごとの ka（ピストン指向性用。他モデルは無視）
        gain = jnp.zeros_like(r)
        for idx, model in groups:
            gain = gain.at[:, idx].set(
                model.amplitude_gain(theta[:, idx], ka[None, idx]).astype(gain.dtype)
            )
        absorption = 10.0 ** (-alphas[None, :] * (r - ma40s4s.R_REF_M) / 20.0)
        amplitude = strength[None, :] / r * gain * absorption
        phase = ks[None, :] * r + phases[None, :]
        contributions = amplitude * jnp.exp(1j * phase)
        return jnp.sum(contributions, axis=1).astype(cdtype)

    return jax.jit(kernel)
