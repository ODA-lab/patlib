"""表示物理量の一元導出（design.md §2.4・§3、specification.md §5.3）.

FieldResult + 粒子 → 表示物理量配列と浮揚領域マスク。表示層・CLI（render）・
プローブはすべてここを呼び、物理式を表示層に書かない（cross-cutting.md）。

- 音圧派生量（spl/rms/instantaneous/phase）: 複素音圧のみから導出（関数 scalar_field）
- 物理派生量（gorkov/u_eff/force_mag/levitation_margin）: 結果の駆動位相で
  アレイを再駆動し physics 層（JAX 自動微分）で計算。結果ごとにキャッシュ
- 浮揚領域マスク（§2.4）: 支持条件 L ≥ β と井戸条件 ΔU > 0 の論理積
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation

from patlib.core import units
from patlib.core.grid import Grid
from patlib.core.types import Precision
from patlib.engine.field_service import FieldResult
from patlib.models.array import TransducerArray
from patlib.models.medium import Medium
from patlib.models.particle import Particle
from patlib.physics.force import effective_potential, radiation_force
from patlib.physics.gorkov import gorkov_potential
from patlib.propagation.point_source import PointSourceModel

#: SPL 計算時の音圧下限 [Pa]（log の発散防止）
_SPL_FLOOR_PA = 1e-12

#: 複素音圧のみから導出できる物理量
PRESSURE_QUANTITIES = ("spl", "rms", "instantaneous", "phase")

#: 粒子・アレイを要する物理量（physics 層で導出）
PHYSICS_QUANTITIES = ("gorkov", "u_eff", "force_mag", "levitation_margin")

#: 全表示物理量
QUANTITIES = PRESSURE_QUANTITIES + PHYSICS_QUANTITIES

#: 既定粒子（水滴相当、cross-cutting.md）。表示側は既定使用の旨を明示すること
DEFAULT_PARTICLE = Particle()

#: 浮揚領域の既定閾値（specification.md §5.3、cross-cutting.md）
DEFAULT_LEVITATION_BETA = 1.0
DEFAULT_WELL_FRACTION = 0.05

#: キャッシュに保持する結果数（直近の低/高解像度 + 断面程度）
_CACHE_RESULTS = 4

#: 浮揚領域オーバーレイの判定グリッド上限（1 軸あたり）。表示解像度と分離し、
#: CPU での対話応答を保つ（96³ の二階自動微分は数分かかるため。report.md §4）
DEFAULT_LEVITATION_DIVISIONS = 32


@dataclass(frozen=True)
class LevitationOverlay:
    """浮揚領域の対話表示用データ（粗視化した判定グリッド上の場）."""

    grid: Grid
    mask: np.ndarray  # bool (Nz, Ny, Nx)
    margin: np.ndarray  # 浮揚余裕率 F_z/(m·g)。井戸近傍以外は 0（計算スキップ）
    depth: np.ndarray  # 井戸深さ ΔU [J]（正が井戸内）


def pressure_scalar(pressure: np.ndarray, quantity: str) -> np.ndarray:
    """複素音圧配列から音圧派生量を導出する（形状は入力どおり）."""
    if quantity == "rms":
        return np.abs(pressure)
    if quantity == "spl":
        return 20.0 * np.log10(np.maximum(np.abs(pressure), _SPL_FLOOR_PA) / units.P0)
    if quantity == "instantaneous":
        # ωt=0 の瞬時値（|p| は RMS 規約のためピークへ √2 倍）
        return np.sqrt(2.0) * np.real(pressure)
    if quantity == "phase":
        return np.angle(pressure)
    raise ValueError(f"未知の表示物理量です: {quantity!r}（{', '.join(QUANTITIES)}）")


def scalar_field(result: FieldResult, quantity: str) -> np.ndarray:
    """複素音圧のみから導出できる表示物理量 (Nz, Ny, Nx) を返す."""
    return pressure_scalar(result.pressure, quantity)


class QuantityService:
    """物理派生量の導出とキャッシュ（結果 × 物理量 × 粒子ごと）."""

    def __init__(
        self,
        array: TransducerArray,
        medium: Medium,
        model: PointSourceModel | None = None,
        precision: Precision = "single",
        particle: Particle | None = None,
    ) -> None:
        self._array = array
        self._medium = medium
        self._model = model or PointSourceModel()
        self._precision: Precision = precision
        self._particle_is_default = particle is None
        self._particle = particle if particle is not None else DEFAULT_PARTICLE
        self._cache: dict[tuple[int, str, Particle], np.ndarray] = {}
        self._keepalive: dict[int, FieldResult] = {}
        #: physics 計算の実行回数（キャッシュ検証用）
        self.compute_count = 0

    @property
    def particle_is_default(self) -> bool:
        """粒子が未指定で既定粒子を使っているか（表示側が明示するための照会）."""
        return self._particle_is_default

    @property
    def particle(self) -> Particle:
        return self._particle

    def scalar(
        self, result: FieldResult, quantity: str, particle: Particle | None = None
    ) -> np.ndarray:
        """表示物理量 (Nz, Ny, Nx) を返す（物理派生量はキャッシュ）."""
        if quantity in PRESSURE_QUANTITIES:
            return scalar_field(result, quantity)
        if quantity not in PHYSICS_QUANTITIES:
            raise ValueError(f"未知の表示物理量です: {quantity!r}（{', '.join(QUANTITIES)}）")

        p = particle if particle is not None else self._particle
        key = (id(result), quantity, p)
        if key not in self._cache:
            self._remember(result)
            self._cache[key] = self._compute(result, quantity, p)
        return self._cache[key]

    def levitation_mask(
        self,
        result: FieldResult,
        particle: Particle | None = None,
        beta: float = DEFAULT_LEVITATION_BETA,
        well_fraction: float = DEFAULT_WELL_FRACTION,
        u_eff_range: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """浮揚領域マスク (Nz, Ny, Nx) bool を返す（design.md §2.4）.

        - 支持条件: levitation_margin ≥ beta（粒子の重力が無効なら恒真）
        - 井戸条件: U_eff < U_min + well_fraction·(U_max − U_min)
        - u_eff_range: 井戸判定に使う (U_min, U_max)。断面 2D の判定で直近 3D の
          レンジを流用するための引数。省略時はこの結果のレンジ
        """
        if beta < 0.0:
            raise ValueError(f"beta（浮揚余裕率の閾値）は 0 以上が必要です: {beta}")
        if not (0.0 < well_fraction <= 1.0):
            raise ValueError(f"well_fraction（井戸深さ比率）は (0, 1] が必要です: {well_fraction}")

        p = particle if particle is not None else self._particle
        u_eff = self.scalar(result, "u_eff", p)
        u_min, u_max = u_eff_range if u_eff_range is not None else (u_eff.min(), u_eff.max())
        if u_max <= u_min:  # 定数場（中立粒子等）: 井戸なし
            return np.zeros(u_eff.shape, dtype=bool)
        well = u_eff < u_min + well_fraction * (u_max - u_min)
        if not p.gravity_enabled:
            return well
        support = self.scalar(result, "levitation_margin", p) >= beta
        return well & support

    def levitation_overlay(
        self,
        result: FieldResult,
        particle: Particle | None = None,
        beta: float = DEFAULT_LEVITATION_BETA,
        well_fraction: float = DEFAULT_WELL_FRACTION,
        max_divisions: int = DEFAULT_LEVITATION_DIVISIONS,
    ) -> LevitationOverlay:
        """浮揚領域の対話表示用オーバーレイを返す（design.md §2.4 の実装最適化）.

        - 判定グリッドは表示解像度と分離し、各軸 max_divisions に間引く
        - 放射力（余裕率）は井戸条件を満たすボクセルの近傍（1 ボクセル膨張）だけ計算する
        - U_eff・余裕率は (結果, 粒子, δ, 分割数) 単位でキャッシュし、β の変更は再計算不要
        """
        if beta < 0.0:
            raise ValueError(f"beta（浮揚余裕率の閾値）は 0 以上が必要です: {beta}")
        if not (0.0 < well_fraction <= 1.0):
            raise ValueError(f"well_fraction（井戸深さ比率）は (0, 1] が必要です: {well_fraction}")
        p = particle if particle is not None else self._particle
        key = (id(result), f"levitation_overlay:{well_fraction}:{max_divisions}", p)
        if key not in self._cache:
            self._remember(result)
            self._cache[key] = self._compute_levitation(result, p, well_fraction, max_divisions)
        grid, u_eff, margin = self._cache[key]

        u_min, u_max = u_eff.min(), u_eff.max()
        depth = (u_min + well_fraction * (u_max - u_min)) - u_eff
        if u_max <= u_min:  # 定数場（中立粒子等）: 井戸なし
            mask = np.zeros(u_eff.shape, dtype=bool)
        else:
            well = depth > 0.0
            mask = well if not p.gravity_enabled else well & (margin >= beta)
        return LevitationOverlay(grid=grid, mask=mask, margin=margin, depth=depth)

    def _compute_levitation(
        self, result: FieldResult, particle: Particle, well_fraction: float, max_divisions: int
    ) -> tuple[Grid, np.ndarray, np.ndarray]:
        self.compute_count += 1
        base = result.grid
        divisions = tuple(min(d, max_divisions) for d in base.divisions)
        if divisions == base.divisions:
            grid = base
        else:
            grid = Grid(bounds=base.bounds, divisions=divisions)
        driven = self._driven_array(result)
        pts = grid.points(self._precision)
        u_eff = effective_potential(
            driven, self._medium, particle, pts, self._precision, self._model
        )
        margin = np.zeros(u_eff.shape)
        u_min, u_max = u_eff.min(), u_eff.max()
        if particle.gravity_enabled and u_max > u_min:
            well = u_eff < u_min + well_fraction * (u_max - u_min)
            region = binary_dilation(well)  # 境界の色補間のため 1 ボクセル膨張
            if region.any():
                force = radiation_force(
                    driven, self._medium, particle, pts[region], self._precision, self._model
                )
                margin[region] = force[:, 2] / (particle.mass * units.GRAVITY_M_S2)
        return grid, u_eff, margin

    def well_depth(
        self,
        result: FieldResult,
        particle: Particle | None = None,
        well_fraction: float = DEFAULT_WELL_FRACTION,
        u_eff_range: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """井戸深さ ΔU = U_ceil − U_eff [J]（正が井戸内。カラーリング用）."""
        if not (0.0 < well_fraction <= 1.0):
            raise ValueError(f"well_fraction（井戸深さ比率）は (0, 1] が必要です: {well_fraction}")
        p = particle if particle is not None else self._particle
        u_eff = self.scalar(result, "u_eff", p)
        u_min, u_max = u_eff_range if u_eff_range is not None else (u_eff.min(), u_eff.max())
        return (u_min + well_fraction * (u_max - u_min)) - u_eff

    def slice_scalar(
        self, slice_result, quantity: str, particle: Particle | None = None
    ) -> np.ndarray:
        """断面結果（SliceResult）の表示物理量 (Nv, Nu) を返す（キャッシュなし）.

        断面は操作中に高頻度で更新されるためキャッシュしない。物理派生量は
        断面観測点に対して physics 層で直接計算する。
        """
        if quantity in PRESSURE_QUANTITIES:
            return pressure_scalar(slice_result.pressure, quantity)
        if quantity not in PHYSICS_QUANTITIES:
            raise ValueError(f"未知の表示物理量です: {quantity!r}（{', '.join(QUANTITIES)}）")
        p = particle if particle is not None else self._particle
        driven = (
            self._array.with_drive(np.asarray(slice_result.phases))
            if slice_result.phases is not None
            else self._array
        )
        pts = slice_result.points
        if quantity == "gorkov":
            return gorkov_potential(driven, self._medium, p, pts, self._precision, self._model)
        if quantity == "u_eff":
            return effective_potential(driven, self._medium, p, pts, self._precision, self._model)
        force = radiation_force(driven, self._medium, p, pts, self._precision, self._model)
        if quantity == "force_mag":
            return np.linalg.norm(force, axis=-1)
        return force[..., 2] / (p.mass * units.GRAVITY_M_S2)

    # ---- 内部 ----

    def _driven_array(self, result: FieldResult) -> TransducerArray:
        if result.phases is None:
            return self._array
        return self._array.with_drive(np.asarray(result.phases))

    def _compute(self, result: FieldResult, quantity: str, particle: Particle) -> np.ndarray:
        self.compute_count += 1
        driven = self._driven_array(result)
        pts = result.grid.points(self._precision)
        if quantity == "gorkov":
            return gorkov_potential(
                driven, self._medium, particle, pts, self._precision, self._model
            )
        if quantity == "u_eff":
            return effective_potential(
                driven, self._medium, particle, pts, self._precision, self._model
            )
        force = radiation_force(driven, self._medium, particle, pts, self._precision, self._model)
        if quantity == "force_mag":
            return np.linalg.norm(force, axis=-1)
        # levitation_margin: L = F_z / (m·g)。重力 OFF でも標準 g で定義する
        # （「音響力が自重を支えられるか」の指標。マスクの恒真化は levitation_mask 側）
        return force[..., 2] / (particle.mass * units.GRAVITY_M_S2)

    def _remember(self, result: FieldResult) -> None:
        """キャッシュキーの id 再利用を防ぐため結果を保持し、古いものから追い出す."""
        rid = id(result)
        if rid in self._keepalive:
            return
        self._keepalive[rid] = result
        while len(self._keepalive) > _CACHE_RESULTS:
            oldest = next(iter(self._keepalive))
            del self._keepalive[oldest]
            self._cache = {k: v for k, v in self._cache.items() if k[0] != oldest}
