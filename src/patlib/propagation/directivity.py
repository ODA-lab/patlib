"""指向性モデル（design.md §2.1）.

共通境界は「(θ [rad], ka) → 振幅係数」（Phase 1 で拡張。ka = 波数 × 素子半径）。
振幅係数は符号を持ち得る（ピストンのサイドローブで負 = 位相反転）。
omni / ma40s4s は ka を無視し、従来の dB 境界（attenuation_db）も互換維持する。
名前（Transducer.directivity_model）で解決する。全実装は JAX で
jit / vmap / grad 可能であること。

MA40S4S 実装はデータシート Fig.3 由来の 5° 刻みテーブル
（patlib.models.ma40s4s）を Catmull-Rom 補間する。テーブルは軸対称
（偶対称）と仮定して三次元へ一般化し、|θ| > 90°（素子背面）は
90° の値でクランプする。対向アレイを導入する際は背面の扱いを再検討する。
"""

from __future__ import annotations

from typing import Protocol

import jax.numpy as jnp

from patlib.models import ma40s4s


class Directivity(Protocol):
    """指向性の共通境界: (θ [rad], ka)（配列可）→ 振幅係数（符号付き）."""

    def amplitude_gain(self, theta_rad: jnp.ndarray, ka: jnp.ndarray) -> jnp.ndarray: ...


class UnknownDirectivityError(KeyError):
    """未知の指向性モデル名."""


class OmniDirectivity:
    """無指向性（テスト・比較用）: 全方位 0 dB."""

    def attenuation_db(self, theta_rad: jnp.ndarray) -> jnp.ndarray:
        return jnp.zeros_like(jnp.asarray(theta_rad, dtype=jnp.result_type(theta_rad, 0.0)))

    def amplitude_gain(self, theta_rad: jnp.ndarray, ka: jnp.ndarray) -> jnp.ndarray:
        del ka
        return jnp.ones_like(jnp.asarray(theta_rad, dtype=jnp.result_type(theta_rad, 0.0)))


class Ma40s4sDirectivity:
    """MA40S4S テーブルの Catmull-Rom 補間（節点で厳密一致、区分的に滑らか）."""

    def __init__(self) -> None:
        self._table = jnp.asarray(ma40s4s.DIRECTIVITY_DB)
        self._step_deg = ma40s4s.ANGLE_STEP_DEG
        self._n = self._table.shape[0]

    def attenuation_db(self, theta_rad: jnp.ndarray) -> jnp.ndarray:
        theta_deg = jnp.abs(jnp.degrees(jnp.asarray(theta_rad)))
        # 偶対称・背面クランプ: |θ| を [0°, 90°] に制限
        t = jnp.clip(theta_deg, 0.0, (self._n - 1) * self._step_deg)
        u = t / self._step_deg
        seg = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, self._n - 2)
        frac = u - seg
        p0 = self._table[jnp.clip(seg - 1, 0, self._n - 1)]
        p1 = self._table[seg]
        p2 = self._table[seg + 1]
        p3 = self._table[jnp.clip(seg + 2, 0, self._n - 1)]
        return _catmull_rom(p0, p1, p2, p3, frac)

    def amplitude_gain(self, theta_rad: jnp.ndarray, ka: jnp.ndarray) -> jnp.ndarray:
        del ka
        return 10.0 ** (self.attenuation_db(theta_rad) / 20.0)


class PistonDirectivity:
    """円形ピストン理論指向性 M2: D = 2·J₁(ka·sinθ) / (ka·sinθ)（design.md §2.1）.

    全域を冪級数 2J₁(x)/x = Σ_m (−1)^m (x/2)^{2m} / (m!·(m+1)!) で評価する。
    x=0 で厳密に 1 となり 0 除算・NaN が構造的に生じない（design.md §2.1 の極限処理）。
    jax.scipy.special.bessel_jn は後退漸化式のため小さい x で float32 が
    オーバーフローし NaN になるので使わない。x ≲ 10（超音波素子の ka は 4 前後）で
    float32 でも安定。D は符号を持つ（サイドローブで負 = 位相反転）。
    """

    _N_TERMS = 25  # x ≲ 10 で打切り誤差 < 1e-15（倍精度は機械精度、単精度は丸め支配）

    def amplitude_gain(self, theta_rad: jnp.ndarray, ka: jnp.ndarray) -> jnp.ndarray:
        x = jnp.asarray(ka) * jnp.sin(jnp.asarray(theta_rad))
        y = (x / 2.0) ** 2
        total = jnp.ones_like(y)
        term = jnp.ones_like(y)
        for m in range(1, self._N_TERMS):
            term = term * (-y) / (m * (m + 1))
            total = total + term
        return total


def _catmull_rom(
    p0: jnp.ndarray, p1: jnp.ndarray, p2: jnp.ndarray, p3: jnp.ndarray, u: jnp.ndarray
) -> jnp.ndarray:
    """一様 Catmull-Rom スプライン（参照実装と同一の係数）."""
    u2 = u * u
    u3 = u2 * u
    return 0.5 * (
        2.0 * p1
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
    )


_REGISTRY: dict[str, Directivity] = {
    "omni": OmniDirectivity(),
    "ma40s4s": Ma40s4sDirectivity(),
    "piston": PistonDirectivity(),
}


def resolve(name: str) -> Directivity:
    """名前から指向性モデルを解決する。未知名は登録済み一覧付きで例外."""
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        available = ", ".join(sorted(_REGISTRY))
        raise UnknownDirectivityError(
            f"未知の指向性モデル名です: {name!r}（登録済み: {available}）"
        ) from exc
