"""観測グリッド定義（design.md §4）.

直方体領域と各軸分割数から観測点座標 (Nz, Ny, Nx, 3) を生成する。
計算前にメモリ見積もりを検証し、過大なグリッドは例外で弾く（design.md §5）。
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from patlib.core.types import DEFAULT_PRECISION, Precision, complex_dtype, float_dtype

AxisBounds = tuple[float, float]
Bounds3 = tuple[AxisBounds, AxisBounds, AxisBounds]

#: 音場配列 1 面あたりの既定メモリ上限 [byte]（グローバル設定値、cross-cutting.md）
#: 2026-08-22 subvolume-analysis: 512³（complex64 1.07 GB）を許容するため 1 GiB → 2 GiB
DEFAULT_MEMORY_LIMIT_BYTES = 2 << 30  # 2 GiB

#: 低解像度／高解像度プロファイルの既定分割数（design.md §4）
#: 2026-08-21 ユーザー要望により各軸 4 倍（32→128 / 96→384）。
#: 384³ の音場 1 面は complex64 で約 453 MB（上限 1 GiB 内）
LOW_RES_DIVISIONS = (128, 128, 128)
HIGH_RES_DIVISIONS = (384, 384, 384)


class GridMemoryError(RuntimeError):
    """グリッドが設定上限を超えるメモリを要する場合の例外."""


class Grid(BaseModel):
    """直方体観測グリッド。bounds は各軸 (min, max) [m]、divisions は各軸分割数."""

    model_config = ConfigDict(frozen=True)

    bounds: Bounds3
    divisions: tuple[int, int, int] = Field(...)

    @model_validator(mode="after")
    def _validate(self) -> Grid:
        for axis, (lo, hi) in zip("xyz", self.bounds, strict=True):
            if not (math.isfinite(lo) and math.isfinite(hi)):
                raise ValueError(f"{axis} 軸の範囲が有限ではありません: min={lo}, max={hi}")
            if not hi > lo:
                raise ValueError(
                    f"{axis} 軸の範囲が退化しています: min={lo}, max={hi}（min < max が必要）"
                )
        for axis, n in zip("xyz", self.divisions, strict=True):
            if n < 1:
                raise ValueError(f"{axis} 軸の分割数は 1 以上が必要です: {n}")
        return self

    @classmethod
    def from_center_size(
        cls,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        divisions: tuple[int, int, int],
    ) -> Grid:
        """中心座標と各軸寸法 [m] から直方体グリッドを作る（部分空間の指定、design §2.1）."""
        bounds = []
        for axis, c, s in zip("xyz", center, size, strict=True):
            if not (math.isfinite(c) and math.isfinite(s)):
                raise ValueError(f"{axis} 軸の中心・寸法が有限ではありません: center={c}, size={s}")
            if s <= 0.0:
                raise ValueError(f"{axis} 軸の寸法は正が必要です: {s}")
            bounds.append((c - s / 2.0, c + s / 2.0))
        return cls(bounds=tuple(bounds), divisions=tuple(divisions))

    @classmethod
    def from_pitch(cls, bounds: Bounds3, pitch: float) -> Grid:
        """ボクセルピッチ [m] から分割数を決める（divisions = floor(幅/pitch) + 1。端点は保持）."""
        if not (math.isfinite(pitch) and pitch > 0.0):
            raise ValueError(f"pitch（ボクセルピッチ）は正の有限値が必要です: {pitch}")
        divisions = []
        for axis, (lo, hi) in zip("xyz", bounds, strict=True):
            if not (math.isfinite(lo) and math.isfinite(hi)):
                raise ValueError(f"{axis} 軸の範囲が有限ではありません: min={lo}, max={hi}")
            divisions.append(int(math.floor((hi - lo) / pitch + 1e-9)) + 1)
        return cls(bounds=tuple(tuple(b) for b in bounds), divisions=tuple(divisions))

    @property
    def num_points(self) -> int:
        nx, ny, nz = self.divisions
        return nx * ny * nz

    def iter_point_chunks(self, chunk_size: int, precision: Precision = DEFAULT_PRECISION):
        """観測点を (開始インデックス, (n, 3) 配列) のチャンクで順に生成する.

        全点配列を作らないため、512³ 級でもピークメモリを「音場 1 面 + チャンク」に抑えられる
        （design §2.6）。順序は points().reshape(-1, 3) と同一（x が最速）。
        """
        if chunk_size < 1:
            raise ValueError(f"チャンクサイズは 1 以上が必要です: {chunk_size}")
        x, y, z = self.axes(precision)
        nx, ny, _ = self.divisions
        total = self.num_points
        for start in range(0, total, chunk_size):
            idx = np.arange(start, min(start + chunk_size, total))
            ix = idx % nx
            iy = (idx // nx) % ny
            iz = idx // (nx * ny)
            yield start, np.stack([x[ix], y[iy], z[iz]], axis=-1)

    def axes(self, precision: Precision = DEFAULT_PRECISION) -> tuple[np.ndarray, ...]:
        """各軸の座標列 (x, y, z) を返す."""
        dtype = float_dtype(precision)
        return tuple(
            np.linspace(lo, hi, n, dtype=dtype)
            for (lo, hi), n in zip(self.bounds, self.divisions, strict=True)
        )

    def points(self, precision: Precision = DEFAULT_PRECISION) -> np.ndarray:
        """観測点座標配列 (Nz, Ny, Nx, 3) を返す。pts[iz, iy, ix] = (x, y, z)."""
        x, y, z = self.axes(precision)
        zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
        return np.stack([xx, yy, zz], axis=-1)

    def estimate_field_bytes(self, precision: Precision = DEFAULT_PRECISION) -> int:
        """複素音場 1 面ぶんの必要メモリ [byte] を見積もる."""
        return self.num_points * np.dtype(complex_dtype(precision)).itemsize

    def validate_memory(
        self,
        precision: Precision = DEFAULT_PRECISION,
        limit_bytes: int = DEFAULT_MEMORY_LIMIT_BYTES,
    ) -> None:
        """メモリ見積もりが上限を超える場合、計算前に例外を出す."""
        required = self.estimate_field_bytes(precision)
        if required > limit_bytes:
            raise GridMemoryError(
                f"グリッド {self.divisions} は音場配列に約 {required / 1e9:.2f} GB を要し、"
                f"上限 {limit_bytes / 1e9:.2f} GB を超えます。分割数を減らしてください。"
            )


def default_grids(bounds: Bounds3) -> tuple[Grid, Grid]:
    """既定の（低解像度, 高解像度）グリッドの組を返す（design.md §4）."""
    return (
        Grid(bounds=bounds, divisions=LOW_RES_DIVISIONS),
        Grid(bounds=bounds, divisions=HIGH_RES_DIVISIONS),
    )
